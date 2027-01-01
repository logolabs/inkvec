//! Smooth areas painted again, one shape to an area instead of one to a band.
//!
//! Runs once after the greedy merge ([`Agglomeration::run`]) and rewrites its components in
//! place, before they are written back to labels.
//!
//! # The problem
//!
//! The merger builds gradients from the bands the palette cut them into, so it can only put
//! whole bands together. Where an artist laid several see-through highlights over one shape
//! (most of Noto's hair, the peach), no union of bands is one gradient, and the shape came
//! back in strips with a visible step at every seam. Cutting such a shape into regions of one
//! gradient each, wherever the cuts go, does not help either: where two highlights overlap
//! the colour is neither's, so the overlap is one more region and its edges are drawn by
//! rounding. They were jagged, and no part of what the artist drew.
//!
//! # The method
//!
//! An *area* is a set of components joined by smooth seams ([`smooth_areas`]): inside it the
//! colour hardly ever jumps, however steeply it may run, as at the rim of a shaded ball. Each
//! area whose fills miss enough is painted again:
//!
//! 1. **Edges** ([`UnionFitter::beside_edge`]): the few places where the colour does jump, a step
//!    that is over within two pixels, cut the area into parts.
//! 2. **Fills** ([`Area::glaze`]): each part takes one fill, a base under as many see-through
//!    layers as pay ([`glaze::solve`]).
//! 3. **The edges' own pixels** go to whichever fill around fits them best ([`Area::place`]).
//! 4. **Lost shapes** ([`Area::missing`]): what is then still far from its fill, and no blend
//!    of two, is a shape of its own again: a line, or the gap between two bristles. It is one
//!    flat colour if its outline can be the reason for the rest ([`Area::soft_flat`]).
//!    One with no edge ([`Area::has_an_edge`]) is left out if the area is cheaper than its bands
//!    without it: shading the fills cannot follow stays as near as they come. A patch cut out of
//!    it follows the rounding, and no artist drew it.
//!
//! The new paint replaces the components only if it is cheaper by the merger's own cost, with
//! every region and layer also charged [`Agglomeration::shape_price`], the bands also for the
//! lines they draw through smooth shading ([`FALSE_LINE`]), and no pixel more than writing it out
//! as it is ([`VERBATIM`]). A fill whose colour changes as fast as an edge does
//! is an edge that was missed, and is refused ([`FillModel::has_edge`]).
//!
//! On a picture that was a JPEG the paint is fitted again until it settles ([`again`]), a gradient
//! must be worth a shape more than a flat colour, whose rim a codec shades, and a line left out
//! where the picture has an edge costs what one drawn where it has none does.
//!
//! Inspired by: S. Chakraborty et al. (2025), Image Vectorization via Gradient
//! Reconstruction, Computer Graphics Forum 44(2), doi:10.1111/cgf.70055, whose regions are
//! also bounded by colour jumps first and given gradients second; one gradient each there.
//!
//! # Measured
//!
//! On the gate's 29 icons with gradients, with this step and without it: false steps inside the
//! artist's shading (`bench/inkvec_bench/steps.py`) 3.2 against 5.4 grey levels at 128 px,
//! 2.4 against 4.3 at 512 px and 6.6 against 9.3 on JPEGs; colour error -7 %, -2 % and -11 %.

use super::*;
use crate::gradient::eval::FillEval;
use crate::gradient::glaze;
use rayon::prelude::*;

mod again;

/// Least colour step of a real edge, in the channel that steps most.
const WALL_STEP: f32 = 4.0 / 255.0;
/// Most of an edge's step that the pixel pairs two to either side of it may still take.
const WALL_FALL: f32 = 0.4;
/// Smallest share of a part, 1 / this, for a flat patch in it to be a layer's solid core,
/// and how many are tried at most.
const MIN_CORE: usize = 66;
const MAX_CORES: usize = 4;
/// Numbers a region or a layer is charged besides its fill's: roughly the outline it needs.
pub(crate) const REGION_PARAMS: f64 = 8.0;
/// What it is charged on top, nats per pixel of the image: a shape has to be seen to be worth
/// its place. Removing one level from a 600th of the image pays for it, or three levels from a
/// 5400th, at any size.
pub(crate) const SHAPE_PRICE: f64 = 0.01;
/// What a pixel of line costs that a fill's edge draws through smooth shading, nats: the two pixels
/// it runs between, written out. Rings around the hair of `noto-emoji/emoji_u1f468_1f3ff_200d_1f393`
/// at 512 px were cheaper than its soft highlights until the lines were charged for; from 20 on
/// they are not, and at 128 px three icons of the gate's 246 change between 0 and 40.
const FALSE_LINE: f64 = 2.0 * VERBATIM;
/// Least step between two fills that is seen as a line.
const FALSE_STEP: f32 = 2.0 / 255.0;
/// Difference no one sees, which costs a fill nothing, sRGB units: a level, and the rounding.
const FORGIVEN: f64 = 1.5 / 255.0;
/// Most that one pixel's misfit can cost, nats: written out as it is, it takes 24 bits. On a
/// clean image that is for the nine of its square, because only a pixel with no edge beside it
/// is looked at ([`UnionFitter::is_evidence`]), and what is lost there is lost around it.
pub(crate) const VERBATIM: f64 = 24.0 * std::f64::consts::LN_2;
const VERBATIM_SQUARE: f64 = 9.0 * VERBATIM;
/// A pixel is explained by a fill within this of it in every channel, before the noise.
const MISFIT: f64 = 1.6 / 255.0;
/// The same for a flat colour: one level of rounding.
const FLAT_MISFIT: f64 = 1.01 / 255.0;
/// What drawing one see-through layer adds to a pixel's error, sRGB units: a renderer rounds
/// after every layer.
const LAYER_ROUNDING: f32 = 0.3 / 255.0;
/// How many pixels a real edge's step takes, and how many more until the colour is level
/// again; and the same where a codec blurred it, which stores chroma at half the resolution.
const SHARP: (usize, usize) = (1, 1);
const BLURRED: (usize, usize) = (4, 2);
/// How far from a pixel the two colours may be whose soft edge it is part of, px: the reach
/// of the evidence test everywhere else ([`blend_partners`]).
const EDGE_REACH: usize = 2;
/// How much a pixel just past a part counts ([`Area::rim`]), a pixel in it counting 1.
const RIM_WEIGHT: f64 = 0.1;
/// Fewest pixels of a lost shape, and fewest that a layer on a flat colour covers, a
/// half-covered one counting half. Two or three strays beside an outline cost as much as a
/// layer, and would turn a flat shape into a shaded one.
const MIN_LOST: usize = 6;
/// Fits an area is charged for: those of the bases, and what the layers cost beside them.
const FITS_PER_AREA: u64 = 8;
/// What a codec leaves on every pixel of a flat colour, nats: an area that misses by less has
/// nothing to paint. Flat logos miss by 0.02 to 0.07, shaded hair and skin by about 1.
const NOISE_MISS: f64 = 0.1;
/// Least length of a seam without its rim for that to speak for the whole, px.
pub(super) const RIMLESS: u32 = 8;

/// One smooth area.
struct Area<'a> {
    fitter: &'a UnionFitter<'a>,
    /// Its pixels, ascending.
    all: Vec<usize>,
    /// Per image pixel: whether it is in the area.
    inside: Vec<bool>,
    /// Per image pixel: evidence for a fill (interior to the area, and no blend with a colour
    /// outside it).
    evidence: Vec<bool>,
    /// The noise beyond rounding, sRGB units, three deviations.
    noise: f64,
    /// The blendings its fills are tried in ([`Agglomeration::spaces`]).
    spaces: &'static [Interp],
    /// What a region or a layer costs ([`Agglomeration::shape_price`]).
    price: f64,
    /// Past this no further layer is tried.
    deadline: Option<inkvec_core::clock::Instant>,
}

/// A fill and the pixels it is for.
#[derive(Clone)]
struct Paint {
    model: FillModel,
    /// Ascending.
    at: Vec<usize>,
    /// The evidence it was found on, ascending; empty if that is not known.
    on: Vec<usize>,
}

impl Paint {
    fn new(model: FillModel, at: Vec<usize>) -> Self {
        let on = Vec::new();
        Self { model, at, on }
    }
}

/// A region of the new paint.
struct Piece {
    px: Vec<usize>,
    fit: FillFit,
    label: u16,
}

/// Paint every smooth area of the merged components again (module docs). Charged to the
/// merger's budget by area, and skipped once that has run out.
pub(super) fn recut(m: &mut Agglomeration) {
    if m.budget.stop.is_some() || m.budget.out_of_time() {
        return;
    }
    let mut areas = missed_areas(m, smooth_areas(m));
    areas.retain(|a| {
        let n: usize = a.iter().map(|&c| m.members[c].len()).sum();
        m.budget.charge(FITS_PER_AREA.saturating_mul(union_work(n)))
    });
    if areas.is_empty() {
        return;
    }
    m.fitter.lin.get_or_init(|| linear_image(m.fitter.rgb));
    let merged = &*m;
    let new: Vec<Option<Vec<Piece>>> = areas.par_iter().map(|a| repaint(merged, a)).collect();
    for (area, pieces) in areas.iter().zip(new) {
        let Some(pieces) = pieces else { continue };
        for &c in area {
            m.alive[c] = false;
            m.members[c].clear();
        }
        for piece in pieces {
            let id = m.members.len() as u32;
            for &p in &piece.px {
                m.group[p] = id;
            }
            m.members.push(piece.px);
            m.fits.push(piece.fit);
            m.alive.push(true);
            m.comp_label.push(piece.label);
        }
    }
}

/// The areas whose fills miss by more than one more shape would cost, with the false lines between
/// them where a codec blurs what they miss. Most do not, and this
/// reads their pixels once, where [`Area`] marks up the whole image.
fn missed_areas(m: &Agglomeration, mut areas: Vec<Vec<usize>>) -> Vec<Vec<usize>> {
    let f = &m.fitter;
    let mut of = vec![usize::MAX; m.members.len()];
    for (k, area) in areas.iter().enumerate() {
        area.iter().for_each(|&c| of[c] = k);
    }
    let missed: Vec<bool> = areas
        .par_iter()
        .enumerate()
        .map(|(k, area)| {
            let inside = |p: usize| of.get(m.group[p] as usize) == Some(&k);
            let missed = area.iter().map(|&c| {
                let eval = m.fits[c].model.eval();
                let seen = m.members[c].iter().filter(|&&p| f.is_evidence(p, inside));
                seen.map(|&p| f.misfit(&eval, p)).sum::<f64>()
            });
            let mut missed = missed.sum::<f64>();
            if f.damaged() && area.len() > 1 {
                let all = area.iter().flat_map(|&c| m.members[c].iter().copied());
                missed += FALSE_LINE * false_lines(m, &m.evals(area), all, inside);
            }
            missed >= m.shape_price()
        })
        .collect();
    let mut keep = missed.iter();
    areas.retain(|_| keep.next() == Some(&true));
    areas
}

/// The components joined by smooth seams, as lists, each ascending.
///
/// A seam is smooth if most of its pixel pairs step little, as everywhere in the merger, or
/// lie beside no edge: a steep ramp has none. The rim of the devil's face
/// (`noto-emoji/emoji_u1f608`, 128 px) runs from `#df0be2` to `#792d85` in seven pixels. The
/// palette cuts that into strips a pixel wide with steps of eight Lab units between them, and
/// by the size of the steps alone no two strips belonged together. In a shape a few pixels thick
/// every pixel is beside an edge, and equal steps are what tells a ramp
/// ([`UnionFitter::steps_of_a_ramp`]).
///
/// A codec smears the outline of a shape, and the smear has a colour some highlight on it has, too:
/// the highlight came with a rim all around the shape, and nine tenths of its seam with the rest
/// were rim. So on a picture that was a JPEG a seam is also smooth if it is where both sides are
/// three pixels thick, for [`RIMLESS`] pixels at least.
fn smooth_areas(m: &Agglomeration) -> Vec<Vec<usize>> {
    let (w, rgb) = (m.fitter.w, m.fitter.rgb);
    let steep = |p: usize, q: usize| m.fitter.beside_edge(p) || m.fitter.beside_edge(q);
    let thick = |p: usize, q: usize| thick(m, p, q);
    // Per pair of components, the lower first: the pixel pairs of their seam that are calm, and of
    // those between two sides that are no mere rim, how many are calm, and how many there are.
    let mut calm: HashMap<(u32, u32), [u32; 3]> = HashMap::new();
    let counted = if m.inner_blends { m.group.len() } else { 0 };
    for p in 0..counted {
        let right = (p % w + 1 < w).then_some(p + 1);
        let below = (p + w < m.group.len()).then_some(p + w);
        for q in [right, below].into_iter().flatten() {
            let (a, b) = (m.group[p], m.group[q]);
            if a == b {
                continue;
            }
            let is_calm = regions::smooth_step(rgb[p], rgb[q])
                || !steep(p, q)
                || m.fitter.steps_of_a_ramp(p, q);
            let is_thick = m.fitter.damaged() && thick(p, q) && thick(q, p);
            let seam = calm.entry((a.min(b), a.max(b))).or_default();
            seam[0] += u32::from(is_calm);
            seam[1] += u32::from(is_calm && is_thick);
            seam[2] += u32::from(is_thick);
        }
    }
    let n = m.members.len();
    let mut seen: Vec<bool> = m.alive.iter().map(|a| !a).collect();
    let mut out = Vec::new();
    for first in 0..n {
        if std::mem::replace(&mut seen[first], true) {
            continue;
        }
        let (mut area, mut at) = (vec![first], 0);
        while at < area.len() {
            let a = area[at];
            at += 1;
            for (&b, &shared) in &m.adj[a] {
                // A speck shares little with anything, and is rarely one of the artist's.
                let speck = m.members[b as usize].len() < 2 * MIN_GRADIENT_PIXELS;
                let pair = ((a as u32).min(b), (a as u32).max(b));
                let [all, calm, thick] = calm.get(&pair).copied().unwrap_or_default();
                let smooth = (speck || shared >= MIN_SHARED_BOUNDARY)
                    && (regions::mostly_calm(all, shared)
                        || thick >= RIMLESS && regions::mostly_calm(calm, thick));
                if smooth && !std::mem::replace(&mut seen[b as usize], true) {
                    area.push(b as usize);
                }
            }
        }
        area.sort_unstable();
        out.push(area);
    }
    out
}

/// Whether `p` and the two pixels on its side of a neighbour `q` are of one component.
pub(super) fn thick(m: &Agglomeration, p: usize, q: usize) -> bool {
    let w = m.fitter.w;
    let by = p as isize - q as isize;
    let row = by.abs() == 1;
    (1..=2).all(|k| {
        let at = p.checked_add_signed(k * by);
        at.is_some_and(|at| m.group.get(at) == Some(&m.group[p]) && (!row || at / w == p / w))
    })
}

/// The new paint of the components `comps`, or `None` where the old one is as cheap.
fn repaint(m: &Agglomeration, comps: &[usize]) -> Option<Vec<Piece>> {
    let mut area = Area::of(m, comps);
    let flats = area.flats(m, comps);
    let (lambda, shape) = (m.fitter.lambda, m.shape_price());
    let price = |fill: &FillModel| lambda * fill.params() + shape * m.fitter.shapes(fill);
    let old = m.evals(comps);
    let missed: f64 = area
        .seen()
        .map(|p| m.fitter.misfit(&old[&m.group[p]], p))
        .sum();
    let lines = FALSE_LINE * false_lines(m, &old, area.all.iter().copied(), |p| area.inside[p]);
    let damaged = m.fitter.damaged();
    let least = if damaged {
        shape.max(NOISE_MISS * area.seen().count() as f64) - lines
    } else {
        shape
    };
    if missed < least {
        return None;
    }
    let old_cost = missed + comps.iter().map(|&c| price(&m.fits[c].model)).sum::<f64>() + lines;

    // Every part takes a fill, and none is cheaper than a flat colour that misses nothing.
    let most = (old_cost / price(&FillModel::Flat([0.0; 3]))).ceil() as usize;
    for (paints, to) in area.paint(m, &old, &flats, most)? {
        let evals: Vec<FillEval> = paints.iter().map(|p| p.model.eval()).collect();
        let left: f64 = area
            .seen()
            .map(|p| m.fitter.misfit(&evals[to[p] as usize], p))
            .sum();
        drop(evals);
        let mut cost = left + paints.iter().map(|p| price(&p.model)).sum::<f64>();
        if damaged {
            cost += FALSE_LINE * area.lost_edges(&m.group, &paints, &to);
        }
        if m.mergedbg {
            eprintln!(
                "  recut {} components, {} px: cost {old_cost:.0} -> {cost:.0} with {} fills, {} layers",
                comps.len(),
                area.all.len(),
                paints.len(),
                paints.iter().map(|p| p.model.glazes().len()).sum::<usize>()
            );
        }
        if cost < old_cost {
            return Some(area.pieces(m, paints, &to));
        }
    }
    None
}

/// How much outline the fills `old` draw through smooth shading, px: the pairs of the pixels `all`
/// that lie on two of them, where these differ by a visible step and the picture does not.
fn false_lines(
    m: &Agglomeration,
    old: &HashMap<u32, FillEval>,
    all: impl Iterator<Item = usize>,
    inside: impl Fn(usize) -> bool,
) -> f64 {
    let f = &m.fitter;
    let at = |fill: &FillEval, p: usize| fill.color_at((p % f.w) as f64, (p / f.w) as f64);
    let mut lines = 0u32;
    for p in all {
        for q in around(p, f.w, f.h).filter(|&q| q > p && inside(q)) {
            if m.group[p] == m.group[q] || !regions::smooth_step(f.rgb[p], f.rgb[q]) {
                continue;
            }
            let (a, b) = (&old[&m.group[p]], &old[&m.group[q]]);
            let (a, b) = (at(a, p), at(b, p));
            // On a picture that was a JPEG a faint edge is worth keeping too: what is false is how
            // much more the fills step than the picture does.
            let own = |k: usize| {
                if f.damaged() {
                    f.rgb[p][k] - f.rgb[q][k]
                } else {
                    0.0
                }
            };
            lines += u32::from((0..3).any(|k| (a[k] - b[k] - own(k)).abs() > FALSE_STEP));
        }
    }
    f64::from(lines)
}

/// How far a fill is from a pixel.
pub(super) struct Miss {
    /// Its term in the χ², what no one sees forgiven ([`FORGIVEN`]).
    pub(super) chi2: f64,
    /// The largest channel difference, sRGB units.
    most: f64,
}

impl Agglomeration<'_> {
    /// What one more region, layer or gradient costs.
    pub(super) fn shape_price(&self) -> f64 {
        let f = &self.fitter;
        f.lambda * REGION_PARAMS + SHAPE_PRICE * (f.w * f.h) as f64
    }

    /// The fills of `comps`, by component.
    fn evals(&self, comps: &[usize]) -> HashMap<u32, FillEval<'_>> {
        let eval = |&c: &usize| (c as u32, self.fits[c].model.eval());
        comps.iter().map(eval).collect()
    }
}

impl UnionFitter<'_> {
    /// Whether the picture was through a codec.
    pub(super) fn damaged(&self) -> bool {
        !self.spoilt.is_empty()
    }

    /// How many shapes a region of this fill is charged as: itself and its layers, and where a codec
    /// may have shaded it, its gradient.
    pub(super) fn shapes(&self, fill: &FillModel) -> f64 {
        let shaded = self.damaged() && fill.is_gradient();
        1.0 + fill.glazes().len() as f64 + f64::from(u8::from(shaded))
    }

    /// Whether pixel `p` is evidence for the fills of an area, `inside` being its pixels:
    /// interior to it, and no blend with a colour outside it.
    pub(super) fn is_evidence(&self, p: usize, inside: impl Fn(usize) -> bool) -> bool {
        let (w, h) = (self.w, self.h);
        let (x, y) = (p % w, p / w);
        x > 0
            && x + 1 < w
            && y > 0
            && y + 1 < h
            && around(p, w, h).all(&inside)
            && (self.spoilt.get(p) != Some(&true) || self.beyond_codec_band(p, &inside))
            && (self.pure[p]
                || regions::all_inside(&self.partner[p], &inside)
                || self.amid_a_ramp(p, &inside))
    }

    /// Whether the neighbours `p < q` are among four pixels in a row that are a steady ramp.
    fn steps_of_a_ramp(&self, p: usize, q: usize) -> bool {
        let (w, h, d) = (self.w, self.h, q - p);
        let (at, end) = if d == 1 { (p % w, w) } else { (p / w, h) };
        (0..=2usize)
            .any(|b| at >= b && at + 3 - b < end && regions::steady_ramp(self.rgb, p - b * d, d))
    }

    /// Whether `p` lies in the middle of a steady ramp ([`regions::steady_ramp`]) inside an area
    /// and beside no edge. Its colour may be a blend of two others, but no edge makes three equal
    /// steps. In a thin shape there is nothing else to go by: of the bar of a dumbbell, five
    /// pixels thick, one row was evidence, and one row of a ramp is a flat colour.
    ///
    /// Counting the pixels at the shape's edge too, where they are in step, was measured worse: soft
    /// edges became gradients (gate, 128 px: gradient gap 0.069 against 0.038).
    fn amid_a_ramp(&self, p: usize, inside: impl Fn(usize) -> bool) -> bool {
        let (w, h) = (self.w, self.h);
        let along = |at: usize, end: usize, d: usize| {
            (1..=2usize).any(|b| {
                at >= b
                    && at + 3 - b < end
                    && (0..=3).all(|k| inside(p + k * d - b * d))
                    && regions::steady_ramp(self.rgb, p - b * d, d)
            })
        };
        (along(p % w, w, 1) || along(p / w, h, w)) && !self.beside_edge(p)
    }

    /// What it costs, nats, that `fill` is not the picture at pixel `p`.
    pub(super) fn misfit(&self, fill: &FillEval, p: usize) -> f64 {
        let most = if self.spoilt.is_empty() {
            VERBATIM_SQUARE
        } else {
            VERBATIM
        };
        (0.5 * self.miss(fill, p, self.rgb[p]).chi2).min(most)
    }

    /// How far `fill` is at pixel `p` from the colour `own`.
    pub(super) fn miss(&self, fill: &FillEval, p: usize, own: [f32; 3]) -> Miss {
        let (x, y) = ((p % self.w) as f64, (p / self.w) as f64);
        let c = fill.color_at(x, y);
        let rounded = LAYER_ROUNDING * fill.blends_at(x, y) as f32;
        let sigma = self.sigma_noise.max(QUANT_HALF_STEP);
        let mut miss = Miss {
            chi2: 0.0,
            most: 0.0,
        };
        for k in 0..3 {
            let d = ((own[k] - c[k]).abs() + rounded) as f64;
            miss.most = miss.most.max(d - f64::from(rounded));
            miss.chi2 += ((d - FORGIVEN).max(0.0) / sigma).powi(2);
        }
        miss
    }

    /// Whether every pixel within the codec's band of `p` ([`carve::CODEC_BAND`]) is `inside`.
    fn beyond_codec_band(&self, p: usize, inside: impl Fn(usize) -> bool) -> bool {
        let (w, h, band) = (self.w, self.h, carve::CODEC_BAND);
        let (x, y) = (p % w, p / w);
        let row =
            |v: usize| (x.saturating_sub(band)..=(x + band).min(w - 1)).map(move |u| v * w + u);
        (y.saturating_sub(band)..=(y + band).min(h - 1)).all(|v| row(v).all(&inside))
    }

    /// Whether pixel `p` is beside a real edge: a colour step that is over within two pixels, or
    /// a few more where a codec blurred it. The flank of a highlight may be as steep, but it goes
    /// on the same way.
    pub(super) fn beside_edge(&self, p: usize) -> bool {
        let blurred = self.spoilt.get(p) == Some(&true);
        beside_edge(self.rgb, (self.w, self.h), p, blurred)
    }
}

impl<'a> Area<'a> {
    fn of(m: &'a Agglomeration<'a>, comps: &[usize]) -> Self {
        let f = &m.fitter;
        let (w, h) = (f.w, f.h);
        let mut all: Vec<usize> = comps
            .iter()
            .flat_map(|&c| m.members[c].iter().copied())
            .collect();
        all.sort_unstable();
        let mut inside = vec![false; w * h];
        for &p in &all {
            inside[p] = true;
        }
        let mut evidence = vec![false; w * h];
        for &p in &all {
            evidence[p] = f.is_evidence(p, |q| inside[q]);
        }
        Area {
            fitter: f,
            all,
            inside,
            evidence,
            noise: 3.0 * (f.sigma_noise - QUANT_HALF_STEP).max(0.0),
            spaces: m.spaces(comps),
            price: m.shape_price(),
            deadline: m.budget.deadline,
        }
    }

    /// The pixels that are evidence, ascending.
    fn seen(&self) -> impl Iterator<Item = usize> + '_ {
        self.all.iter().copied().filter(|&p| self.evidence[p])
    }

    /// How far `fill` is from pixel `p`.
    fn miss(&self, fill: &FillEval, p: usize) -> Miss {
        self.fitter.miss(fill, p, self.fitter.rgb[p])
    }

    /// The χ² of `px` under `fill`, from at most about [`FIT_PIXELS_CAP`] of them.
    fn chi2(&self, fill: &FillModel, px: &[usize]) -> f64 {
        let eval = fill.eval();
        let some = strided_union([px, &[]]);
        let sum: f64 = some.iter().map(|&p| self.miss(&eval, p).chi2).sum();
        sum * px.len() as f64 / some.len().max(1) as f64
    }

    /// `fill` priced on `px`.
    fn priced(&self, fill: FillModel, px: &[usize]) -> FillFit {
        let (chi2, params) = (self.chi2(&fill, px), fill.params());
        FillFit {
            model: fill,
            chi2,
            params,
            cost: 0.5 * chi2 + self.fitter.lambda * params,
        }
    }

    /// One fill for `px` (ascending): a base with see-through layers over it. The base starts
    /// as the best gradient of them all, as the flat colour most of them have, and as the best
    /// gradient of those that are not flat. `thorough`: [`glaze::Seen::thorough`].
    fn glaze(&self, px: &[usize], flats: &[Paint], thorough: usize) -> FillFit {
        let place = |p: usize| ((p % self.fitter.w) as f64, (p / self.fitter.w) as f64);
        let mut cores: Vec<(usize, glaze::Core)> = Vec::new();
        let mut flat = vec![false; px.len()];
        for f in flats {
            let at: Vec<usize> =
                f.at.iter()
                    .filter_map(|p| px.binary_search(p).ok())
                    .collect();
            if at.len() < MIN_GRADIENT_PIXELS.max(px.len() / MIN_CORE) {
                continue;
            }
            at.iter().for_each(|&i| flat[i] = true);
            let xy = |i: usize| place(px[i]);
            let n = at.len() as f64;
            let mean =
                |g: &dyn Fn((f64, f64)) -> f64| at.iter().map(|&i| g(xy(i))).sum::<f64>() / n;
            let (cx, cy) = (mean(&|q| q.0), mean(&|q| q.1));
            let spread = (
                mean(&|q| (q.0 - cx) * (q.0 - cx)),
                mean(&|q| (q.0 - cx) * (q.1 - cy)),
                mean(&|q| (q.1 - cy) * (q.1 - cy)),
            );
            let color = f.model.representative();
            cores.push((
                at.len(),
                glaze::Core {
                    color,
                    at: (cx, cy),
                    spread,
                },
            ));
        }
        cores.sort_by_key(|c| std::cmp::Reverse(c.0));
        cores.truncate(MAX_CORES);
        let cores: Vec<glaze::Core> = cores.into_iter().map(|c| c.1).collect();
        let bare: Vec<usize> = px
            .iter()
            .zip(&flat)
            .filter(|q| !q.1)
            .map(|q| *q.0)
            .collect();
        let mut starts = vec![self.fit(px).model];
        if let Some(c) = cores.first() {
            starts.push(FillModel::Flat(c.color));
            if bare.len() >= 4 * MIN_GRADIENT_PIXELS {
                starts.push(self.fit(&bare).model);
            }
        }
        let layer = self.price;
        let rim = self.rim(px);
        let narrowest = least_ramp(self.fitter.sigma_noise);
        let covers = |glaze: &Glaze| {
            let turn = glaze.sin_cos();
            let on = |&p: &usize| glaze.opacity_at(place(p).0, place(p).1, turn);
            px.iter().map(on).sum::<f64>()
        };
        // A flat colour with layers that hardly show on it.
        let is_flat = |f: &FillModel| {
            matches!(f, FillModel::Glazed { base, glazes } if !base.is_gradient()
                && glazes.iter().all(|g| covers(g) < MIN_LOST as f64))
        };
        let cost = |f: &FillModel| {
            if f.has_edge(narrowest) || is_flat(f) {
                return f64::INFINITY;
            }
            let eval = f.eval();
            let past: f64 = rim
                .iter()
                .map(|&(p, c)| self.fitter.miss(&eval, p, c).chi2)
                .sum();
            self.priced(f.clone(), px).cost
                + 0.5 * RIM_WEIGHT * past
                + layer * f.glazes().len() as f64
        };
        let late = || {
            self.deadline
                .is_some_and(|d| inkvec_core::clock::Instant::now() >= d)
        };
        let seen = glaze::Seen {
            rgb: self.fitter.rgb,
            size: (self.fitter.w, self.fitter.h),
            px,
            rim: &rim,
            rim_weight: RIM_WEIGHT,
            // Just past what is refused, for the rounding.
            least_ramp: narrowest.1 * 1.000_001,
            thorough,
        };
        let least = layer + self.fitter.lambda * Glaze::LEAST_PARAMS;
        self.priced(glaze::solve(&seen, &starts, &cores, cost, least, late), px)
    }

    /// The pixels just past `px` (ascending), each with the colour the inside goes on to. They
    /// are blends, so no evidence of their own, but the fill is drawn there too: on
    /// `noto-emoji/emoji_u1f9d1_1f3fd_200d_1f393` one was twice as light a pixel past the last
    /// it had been fitted to.
    fn rim(&self, px: &[usize]) -> Vec<(usize, [f32; 3])> {
        let (w, h) = (self.fitter.w as isize, self.fitter.h as isize);
        let rgb = self.fitter.rgb;
        let own = self.mask(px);
        let at = |x: isize, y: isize| {
            let p = (y * w + x) as usize;
            (x >= 0 && y >= 0 && x < w && y < h && own[p]).then_some(p)
        };
        let mut out: Vec<(usize, [f32; 3])> = Vec::new();
        for &p in px {
            let (x, y) = (p as isize % w, p as isize / w);
            for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                if at(x + dx, y + dy).is_some() {
                    continue;
                }
                let slope: [f32; 3] = match at(x - 3 * dx, y - 3 * dy) {
                    Some(q) => std::array::from_fn(|k| (rgb[p][k] - rgb[q][k]) / 3.0),
                    None => [0.0; 3],
                };
                for step in 1..=EDGE_REACH as isize {
                    let (u, v) = (x + step * dx, y + step * dy);
                    if u < 0 || v < 0 || u >= w || v >= h || self.evidence[(v * w + u) as usize] {
                        break;
                    }
                    let on = |k: usize| (rgb[p][k] + step as f32 * slope[k]).clamp(0.0, 1.0);
                    out.push(((v * w + u) as usize, std::array::from_fn(on)));
                }
            }
        }
        // Reached from several sides: the first, which is the same on every run.
        out.sort_by_key(|q| q.0);
        out.dedup_by_key(|q| q.0);
        out
    }

    /// The area cut at its real edges only, each part under one fill, and the paint of every
    /// image pixel of the area: first without the lost shapes that have no edge, if there are any,
    /// then with all of them. `None` if that is `most` parts or more.
    fn paint(
        &self,
        m: &Agglomeration,
        old: &HashMap<u32, FillEval>,
        flats: &[Paint],
        most: usize,
    ) -> Option<Vec<(Vec<Paint>, Vec<u32>)>> {
        let open = self
            .all
            .iter()
            .copied()
            .filter(|&p| !self.fitter.beside_edge(p));
        let open: Vec<usize> = open.collect();
        let mut parts = self.parts(&open);
        parts.retain(|p| p.len() >= 2 * MIN_GRADIENT_PIXELS);
        if parts.len() >= most {
            // Specks between the edges a codec blurred: what is a shape is found again below.
            if !self.fitter.damaged() || most < 2 {
                return None;
            }
            parts.sort_by_key(|p| std::cmp::Reverse(p.len()));
            parts.truncate(most - 1);
            parts.sort_by_key(|p| p[0]);
        }
        let paints: Vec<Paint> = parts
            .into_par_iter()
            .map(|at| {
                let seen: Vec<usize> = at.iter().copied().filter(|&p| self.evidence[p]).collect();
                let fit = if seen.len() < MIN_GRADIENT_PIXELS {
                    self.fit(&at)
                } else {
                    self.glaze(&seen, flats, glaze::THOROUGH)
                };
                Paint {
                    model: fit.model,
                    at,
                    on: seen,
                }
            })
            .collect();
        let mut to = self.place(&paints)?;
        let mut paints = paints;
        if self.fitter.damaged() {
            (paints, to) = self.settled(paints, to, flats);
        }
        let lost = self.missing(m, old, &paints, &to);
        if lost.is_empty() {
            return Some(vec![(paints, to)]);
        }
        let edged: Vec<Paint> = (lost.iter().filter(|l| self.has_an_edge(&l.at)))
            .cloned()
            .collect();
        let mut out = Vec::new();
        if edged.len() < lost.len() {
            out.push(self.with(&paints, &to, edged)?);
        }
        out.push(self.with(&paints, &to, lost)?);
        Some(out)
    }

    /// `paints`, `to` being the one of every pixel, with the shapes `more` cut out of them.
    fn with(
        &self,
        paints: &[Paint],
        to: &[u32],
        more: Vec<Paint>,
    ) -> Option<(Vec<Paint>, Vec<u32>)> {
        if more.is_empty() {
            return Some((paints.to_vec(), to.to_vec()));
        }
        let (mut paints, mut to) = (paints.to_vec(), to.to_vec());
        for &p in more.iter().flat_map(|new| &new.at) {
            to[p] = u32::MAX;
        }
        for (k, paint) in paints.iter_mut().enumerate() {
            paint.at.retain(|&p| to[p] == k as u32);
        }
        paints.extend(more);
        let to = self.place(&paints)?;
        Some((paints, to))
    }

    /// The paint of every pixel: a part's own; beside an edge, whichever of the paints
    /// around fits it best, ring by ring.
    fn place(&self, paints: &[Paint]) -> Option<Vec<u32>> {
        let evals: Vec<FillEval> = paints.iter().map(|p| p.model.eval()).collect();
        let mut to = vec![u32::MAX; self.inside.len()];
        for (k, paint) in paints.iter().enumerate() {
            for &p in &paint.at {
                to[p] = k as u32;
            }
        }
        let all = self.all.iter().copied();
        let whole = self.grow(&evals, &mut to, all.filter(|&p| self.inside[p]));
        self.gather(&evals, &mut to, self.price);
        whole.then_some(to)
    }

    /// Give those of the pixels `at` that have no paint yet the one within [`EDGE_REACH`] that
    /// comes closest, from where there is one on inwards. Whether all have one then.
    fn grow(&self, evals: &[FillEval], to: &mut [u32], at: impl Iterator<Item = usize>) -> bool {
        let (w, h) = (self.fitter.w, self.fitter.h);
        let open = |to: &[u32], p: usize| self.inside[p] && to[p] == u32::MAX;
        let near = |p: usize| {
            let (x, y) = (p % w, p / w);
            let across = x.saturating_sub(EDGE_REACH)..(x + EDGE_REACH + 1).min(w);
            let down = y.saturating_sub(EDGE_REACH)..(y + EDGE_REACH + 1).min(h);
            down.flat_map(move |v| across.clone().map(move |u| v * w + u))
        };
        let at: Vec<usize> = at.filter(|&p| to[p] == u32::MAX).collect();
        let mut left = at.len();
        // Those with a paint in reach, ring by ring.
        let mut ring: Vec<usize> = at
            .into_iter()
            .filter(|&p| near(p).any(|q| self.inside[q] && to[q] != u32::MAX))
            .collect();
        while !ring.is_empty() {
            let found: Vec<u32> = ring
                .par_iter()
                .with_min_len(256)
                .map(|&p| {
                    let mut around: Vec<u32> = Vec::with_capacity(4);
                    for q in near(p) {
                        if self.inside[q] && to[q] != u32::MAX && !around.contains(&to[q]) {
                            around.push(to[q]);
                        }
                    }
                    let off = |k: u32| self.miss(&evals[k as usize], p).most;
                    let best = match around[..] {
                        [only] => Some((0.0, only)),
                        _ => (around.iter().map(|&k| (off(k), k)))
                            .min_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1))),
                    };
                    best.map_or(u32::MAX, |b| b.1)
                })
                .collect();
            left -= ring.len();
            for (&p, k) in ring.iter().zip(found) {
                to[p] = k;
            }
            let mut next: Vec<usize> = ring
                .iter()
                .flat_map(|&p| near(p))
                .filter(|&q| open(to, q))
                .collect();
            next.sort_unstable();
            next.dedup();
            ring = next;
        }
        left == 0
    }

    /// Give what came loose from its part to the paint around that fits it best, unless a shape
    /// of its own, for `price`, is cheaper.
    fn gather(&self, evals: &[FillEval], to: &mut [u32], price: f64) {
        let (w, h) = (self.fitter.w, self.fitter.h);
        let mut found: Vec<Vec<usize>> = vec![Vec::new(); evals.len()];
        for &p in &self.all {
            if let Some(px) = found.get_mut(to[p] as usize) {
                px.push(p);
            }
        }
        for (k, px) in found.iter().enumerate() {
            let parts = self.parts(px);
            let most = parts.iter().map(Vec::len).max();
            for part in parts.iter().filter(|q| Some(q.len()) != most) {
                let mut near: Vec<u32> = part
                    .iter()
                    .flat_map(|&p| around(p, w, h))
                    .filter(|&q| self.inside[q] && to[q] != k as u32)
                    .map(|q| to[q])
                    .collect();
                near.sort_unstable();
                near.dedup();
                let off = |j: u32| -> f64 {
                    part.iter()
                        .map(|&p| 0.5 * self.miss(&evals[j as usize], p).chi2)
                        .sum()
                };
                let own = off(k as u32) + price;
                let best = near
                    .iter()
                    .map(|&j| (off(j), j))
                    .min_by(|a, b| a.0.total_cmp(&b.0));
                if let Some((_, j)) = best.filter(|b| b.0 <= own) {
                    part.iter().for_each(|&p| to[p] = j);
                }
            }
        }
    }

    /// Whether `p` is a blend of two of the paints around it: a pixel of an edge.
    fn mixed(&self, evals: &[FillEval], to: &[u32], p: usize) -> bool {
        let (w, h) = (self.fitter.w, self.fitter.h);
        let (x, y) = (p % w, p / w);
        let mut near: Vec<u32> = Vec::new();
        for v in y.saturating_sub(EDGE_REACH)..(y + EDGE_REACH + 1).min(h) {
            for u in x.saturating_sub(EDGE_REACH)..(x + EDGE_REACH + 1).min(w) {
                let q = v * w + u;
                if self.inside[q] && !near.contains(&to[q]) {
                    near.push(to[q]);
                }
            }
        }
        let own = self.fitter.rgb[p];
        let colors: Vec<[f32; 3]> = near
            .iter()
            .map(|&k| evals[k as usize].color_at(x as f64, y as f64))
            .collect();
        colors.iter().enumerate().any(|(i, a)| {
            colors[..i].iter().any(|b| {
                let ab: [f32; 3] = std::array::from_fn(|k| b[k] - a[k]);
                let ap: [f32; 3] = std::array::from_fn(|k| own[k] - a[k]);
                let long: f32 = ab.iter().map(|v| v * v).sum();
                let along: f32 = ab.iter().zip(ap).map(|(u, v)| u * v).sum();
                let t = (along / long.max(1e-9)).clamp(0.0, 1.0);
                (0..3).all(|k| (ap[k] - t * ab[k]).abs() <= WALL_STEP)
            })
        })
    }

    /// Shapes the parts lost: connected pixels far from their paint, each under the best of a
    /// fill of its own and their old one, where that pays.
    fn missing(
        &self,
        m: &Agglomeration,
        old: &HashMap<u32, FillEval>,
        paints: &[Paint],
        to: &[u32],
    ) -> Vec<Paint> {
        let evals: Vec<FillEval> = paints.iter().map(|p| p.model.eval()).collect();
        // A line a pixel or two wide is no evidence, but its old fill may say what it is.
        let known = |p: usize| {
            let fill = old.get(&m.group[p]);
            self.evidence[p] || fill.is_some_and(|f| self.miss(f, p).most <= MISFIT + self.noise)
        };
        let far = |p: usize| {
            let miss = self.miss(&evals[to[p] as usize], p);
            miss.most > f64::from(WALL_STEP)
        };
        let all = self.all.iter().copied();
        let off: Vec<usize> = all
            .filter(|&p| far(p) && known(p) && !self.mixed(&evals, to, p))
            .collect();
        let mut out = Vec::new();
        for at in self.parts(&off) {
            if at.len() < MIN_LOST {
                continue;
            }
            let was: f64 = at
                .iter()
                .map(|&p| self.miss(&evals[to[p] as usize], p).chi2)
                .sum();
            let under = |p: usize| {
                let (x, y) = ((p % self.fitter.w) as f64, (p / self.fitter.w) as f64);
                evals[to[p] as usize].color_at(x, y)
            };
            let mut fits = vec![self.soft_flat(&at, under), self.fit(&at)];
            let c = m.group[at[0]];
            if old.contains_key(&c) {
                fits.push(self.priced(m.fits[c as usize].model.clone(), &at));
            }
            let best = fits.into_iter().min_by(|a, b| a.cost.total_cmp(&b.cost));
            if let Some(fit) = best {
                if fit.cost + self.price < 0.5 * was {
                    out.push(Paint::new(fit.model, at));
                }
            }
        }
        out
    }

    /// Whether most of the border of `at` (ascending) with the rest of the area is a step in the
    /// picture, not a line through smooth shading.
    fn has_an_edge(&self, at: &[usize]) -> bool {
        let f = self.fitter;
        let (mut calm, mut all) = (0u32, 0u32);
        for &p in at {
            for q in around(p, f.w, f.h) {
                if self.inside[q] && at.binary_search(&q).is_err() {
                    all += 1;
                    calm += u32::from(
                        regions::smooth_step(f.rgb[p], f.rgb[q])
                            || !(f.beside_edge(p) || f.beside_edge(q))
                            || f.steps_of_a_ramp(p.min(q), p.max(q)),
                    );
                }
            }
        }
        !regions::mostly_calm(calm, all)
    }

    /// The shape `at` (ascending) as one flat colour, `under` being what it lies on. A pixel
    /// within [`EDGE_REACH`] of the outside may be any blend of the two, so a thin line or the
    /// tip of a wedge, with hardly a pixel of its own, is not taken for a gradient.
    fn soft_flat(&self, at: &[usize], under: impl Fn(usize) -> [f32; 3]) -> FillFit {
        let f = self.fitter;
        let far = |p: usize| {
            let u = under(p);
            (0..3).fold(0.0f32, |m, k| m.max((f.rgb[p][k] - u[k]).abs()))
        };
        // Its colour is that of the pixels it covers whole: those farthest from what is under.
        let full = (at.iter().copied())
            .max_by(|&a, &b| far(a).total_cmp(&far(b)).then(b.cmp(&a)))
            .unwrap_or(at[0]);
        let near = |p: usize| {
            let most = (FLAT_MISFIT + self.noise) as f32;
            (0..3).all(|k| (f.rgb[p][k] - f.rgb[full][k]).abs() <= most)
        };
        let (mut sum, mut n) = ([0.0f64; 3], 0.0);
        for &p in at.iter().filter(|&&p| near(p)) {
            (0..3).for_each(|k| sum[k] += f64::from(f.rgb[p][k]));
            n += 1.0;
        }
        let colour: [f32; 3] = std::array::from_fn(|k| (sum[k] / n) as f32);
        let model = FillModel::Flat(colour);
        let eval = model.eval();
        let whole = self.mask(at);
        let chi2 = at.iter().map(|&p| {
            let own = f.rgb[p];
            if !self.near_outside(&whole, p) {
                return f.miss(&eval, p, own).chi2;
            }
            // The blend nearest to the pixel; what is left of the difference is a miss.
            let u = under(p);
            let ab: [f32; 3] = std::array::from_fn(|k| colour[k] - u[k]);
            let along: f32 = (0..3).map(|k| (own[k] - u[k]) * ab[k]).sum();
            let long: f32 = ab.iter().map(|v| v * v).sum();
            let t = (along / long.max(1e-9)).clamp(0.0, 1.0);
            let as_if = std::array::from_fn(|k| own[k] + (1.0 - t) * ab[k]);
            f.miss(&eval, p, as_if).chi2
        });
        let (chi2, params) = (chi2.sum::<f64>(), model.params());
        FillFit {
            model,
            chi2,
            params,
            cost: 0.5 * chi2 + f.lambda * params,
        }
    }

    /// Per pixel of the picture, whether it is one of `px`.
    fn mask(&self, px: &[usize]) -> Vec<bool> {
        let mut own = vec![false; self.fitter.w * self.fitter.h];
        px.iter().for_each(|&p| own[p] = true);
        own
    }

    /// Whether a pixel within [`EDGE_REACH`] of `p` is not one of `own` ([`Self::mask`]).
    fn near_outside(&self, own: &[bool], p: usize) -> bool {
        let (w, h) = (self.fitter.w, self.fitter.h);
        let (x, y) = (p % w, p / w);
        (y.saturating_sub(EDGE_REACH)..(y + EDGE_REACH + 1).min(h)).any(|v| {
            (x.saturating_sub(EDGE_REACH)..(x + EDGE_REACH + 1).min(w)).any(|u| !own[v * w + u])
        })
    }

    /// The best fill for `px`. A step is not looked for: a smooth area has none.
    fn fit(&self, px: &[usize]) -> FillFit {
        let f = self.fitter;
        let best = select(fit_pixels_with_lin(
            f.rgb,
            f.lin.get().map(Vec::as_slice),
            f.w,
            f.h,
            &strided_union([px, &[]]),
            |p| self.inside[p],
            |p| self.evidence[p],
            self.spaces,
            true,
            f.sigma_noise,
            f.lambda,
        ));
        self.priced(best.model, px)
    }

    /// The 4-connected parts of a pixel set, each ascending, by first pixel.
    fn parts(&self, px: &[usize]) -> Vec<Vec<usize>> {
        let (w, h) = (self.fitter.w, self.fitter.h);
        let mut left = self.mask(px);
        let mut out = Vec::new();
        for &first in px {
            if !std::mem::replace(&mut left[first], false) {
                continue;
            }
            let (mut part, mut at) = (vec![first], 0);
            while at < part.len() {
                for q in around(part[at], w, h) {
                    if std::mem::replace(&mut left[q], false) {
                        part.push(q);
                    }
                }
                at += 1;
            }
            part.sort_unstable();
            out.push(part);
        }
        out
    }

    /// Step 1: the area's flat colours with the pixels they explain. The soft edges between
    /// them stop being evidence: they belong to neither, and are not a gradient either.
    ///
    /// A component's flat fill is a colour the artist used, and not one level of a ramp, when
    /// it is within a level of 70 % of the component's evidence and within rounding of half.
    fn flats(&mut self, m: &Agglomeration, comps: &[usize]) -> Vec<Paint> {
        let mut flats: Vec<Paint> = Vec::new();
        for &c in comps {
            let FillModel::Flat(colour) = m.fits[c].model else {
                continue;
            };
            let eval = m.fits[c].model.eval();
            let off: Vec<f64> = m.members[c]
                .iter()
                .filter(|&&p| self.evidence[p])
                .map(|&p| self.miss(&eval, p).most - self.noise)
                .collect();
            let within = |d: f64| off.iter().filter(|&&o| o <= d).count();
            let known = flats.iter().any(|f| {
                matches!(f.model, FillModel::Flat(g)
                    if (0..3).all(|k| (g[k] - colour[k]).abs() < 1.5 / 255.0))
            });
            if !known
                && off.len() >= 2 * MIN_GRADIENT_PIXELS
                && 10 * within(FLAT_MISFIT) >= 7 * off.len()
                && 2 * within(1.02 * QUANT_HALF_STEP) >= off.len()
            {
                flats.push(Paint::new(m.fits[c].model.clone(), Vec::new()));
            }
        }
        let evals: Vec<FillEval> = flats.iter().map(|f| f.model.eval()).collect();
        let mut of = vec![usize::MAX; self.inside.len()];
        let mut rest = Vec::new();
        for p in self.seen() {
            let nearest = (0..evals.len())
                .map(|k| (self.miss(&evals[k], p).most, k))
                .min_by(|a, b| a.0.total_cmp(&b.0));
            match nearest {
                Some((off, k)) if off <= FLAT_MISFIT + self.noise => of[p] = k,
                _ => rest.push(p),
            }
        }
        rest.retain(|&p| self.blends(&flats, &of, p));
        drop(evals);
        for p in rest {
            self.evidence[p] = false;
        }
        for p in self.seen() {
            if let Some(flat) = flats.get_mut(of[p]) {
                flat.at.push(p);
            }
        }
        flats
    }

    /// Whether pixel `p` is the soft edge between two flats, `of` being the flat of every pixel
    /// that has one: they lie within [`EDGE_REACH`] of it, and its colour between theirs.
    fn blends(&self, flats: &[Paint], of: &[usize], p: usize) -> bool {
        let (w, h) = (self.fitter.w, self.fitter.h);
        let (x, y) = (p % w, p / w);
        let mut near: Vec<[f32; 3]> = Vec::new();
        for v in y.saturating_sub(EDGE_REACH)..(y + EDGE_REACH + 1).min(h) {
            for u in x.saturating_sub(EDGE_REACH)..(x + EDGE_REACH + 1).min(w) {
                if let Some(FillModel::Flat(c)) = flats.get(of[v * w + u]).map(|f| &f.model) {
                    if !near.contains(c) {
                        near.push(*c);
                    }
                }
            }
        }
        let c = self.fitter.rgb[p];
        let between = |a: &[f32; 3], b: &[f32; 3]| {
            let level = FLAT_MISFIT as f32;
            (0..3).all(|k| (a[k].min(b[k]) - level..=a[k].max(b[k]) + level).contains(&c[k]))
        };
        (1..near.len()).any(|j| (0..j).any(|i| between(&near[i], &near[j])))
    }

    /// The paints as regions, one per connected part, each under the label most of
    /// the paint's pixels had.
    fn pieces(&self, m: &Agglomeration, paints: Vec<Paint>, to: &[u32]) -> Vec<Piece> {
        let mut px: Vec<Vec<usize>> = vec![Vec::new(); paints.len()];
        for &p in &self.all {
            px[to[p] as usize].push(p);
        }
        let mut out = Vec::new();
        for (paint, px) in paints.into_iter().zip(px) {
            let mut votes: std::collections::BTreeMap<u16, usize> = Default::default();
            for &p in &px {
                *votes.entry(m.comp_label[m.group[p] as usize]).or_default() += 1;
            }
            let most = votes.into_iter().rev().max_by_key(|v| v.1);
            let label = most.map_or(0, |v| v.0);
            for part in self.parts(&px) {
                let seen: Vec<usize> = part.iter().copied().filter(|&p| self.evidence[p]).collect();
                out.push(Piece {
                    fit: self.priced(paint.model.clone(), &seen),
                    px: part,
                    label,
                });
            }
        }
        out
    }
}

/// Whether pixel `p` of an image of `N` channels is beside a colour step that is over within two
/// pixels, or, where a codec `blurred` it, within a few more.
pub(crate) fn beside_edge<const N: usize>(
    px: &[[f32; N]],
    (w, h): (usize, usize),
    p: usize,
    blurred: bool,
) -> bool {
    let step = |p: usize, q: usize| -> [f32; N] { std::array::from_fn(|k| px[q][k] - px[p][k]) };
    let dot = |a: [f32; N], b: [f32; N]| (1..N).fold(a[0] * b[0], |s, k| s + a[k] * b[k]);
    let edge = |x: usize, end: usize, p: usize, d: usize, (long, gap): (usize, usize)| {
        if x + long >= end {
            return false;
        }
        let here = step(p, p + long * d);
        let goes_on = WALL_FALL * dot(here, here);
        let next = long + gap;
        here.iter().any(|v| v.abs() >= WALL_STEP)
            && !(x >= next && dot(step(p - next * d, p - gap * d), here) > goes_on)
            && !(x + next + long < end
                && dot(step(p + next * d, p + (next + long) * d), here) > goes_on)
    };
    let (x, y) = (p % w, p / w);
    let beside = |shape: (usize, usize)| {
        (0..=shape.0).any(|b| {
            (x >= b && edge(x - b, w, p - b, 1, shape))
                || (y >= b && edge(y - b, h, p - b * w, w, shape))
        })
    };
    beside(SHARP) || blurred && beside(BLURRED)
}

/// The 4-neighbours of pixel `p` in a `w × h` image.
pub(crate) fn around(p: usize, w: usize, h: usize) -> impl Iterator<Item = usize> {
    let (x, y) = (p % w, p / w);
    [
        (x > 0).then(|| p - 1),
        (x + 1 < w).then(|| p + 1),
        (y > 0).then(|| p - w),
        (y + 1 < h).then(|| p + w),
    ]
    .into_iter()
    .flatten()
}
