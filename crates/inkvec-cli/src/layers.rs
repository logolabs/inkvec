//! Layers: each face completed behind what is painted over it.
//!
//! **The problem.** The emitter paints faces back to front, so a face's outline is only
//! seen where nothing painted later covers it. It already uses that where faces nest -- a
//! face draws its outer rings and the faces inside it paint its holes -- but not where they
//! sit side by side: there a face draws exactly what it shows, its shared edge with the
//! neighbour painted over it is written twice, and the anti-aliasing seam that leaves is
//! patched by moving it half a pixel under the neighbour ([`crate::seams`]). An artist draws
//! the lower shape whole instead: a blue rectangle with two white triangles over it, not
//! the blue that shows between them (`openmoji/1F3F4-E0069-E0074-E0062-E0061-E007F`: 20
//! numbers in the artist's file, 54 in the trace before this stage).
//!
//! **The theorem.** With the paint order fixed, a shape `E` drawn for a face that shows `V`,
//! under the regions `U` painted after it, leaves every visible point unchanged exactly
//! when `V ⊆ E ⊆ V ∪ U` (`docs/theory/chain-representation.md`, R4.1; in Lean,
//! `InkvecTheory.Design.Layers.painter_interval_iff`). The condition names no other face's
//! shape, so each face is completed on its own; and inside the interval the pixels do not
//! care, so the shape is the cheapest one in it: here, the one with the fewest numbers the
//! gate counts.
//!
//! Anti-aliasing adds one effect the theorem's exact areas do not have: where a completed
//! edge meets the rim of what covers it and a third paint, the edge pixel composites all
//! three (R4.1b of the chain page). The inputs are renders of the artists' own layered
//! files, which have exactly that mix wherever the artist layered (a face's disc under a
//! shading crescent that reaches its rim), so the upper bound is the exact interval `V ∪ U`
//! ([`allowed_region`], with a margin [`MARGIN`] of zero), and
//! the candidates try first to reach [`REACH`] under the cover, which keeps their edge out
//! of the cover's own anti-aliasing where there is room.
//!
//! **The method.** For every painted, opaque face with something painted over it, in the
//! paint ranks the first writing pass settled ([`crate::emit`]):
//!
//! 1. the regions: `E` the face as written now, `U` everything painted later that paints
//!    opaque (faces and the strokes of [`crate::ribbons`], which go on top of everything),
//!    `V = E \ U`, and the allowed region `H = V ∪ U`;
//! 2. candidate shapes, cheapest first: a circle or an ellipse through the face's own
//!    boundary (the part no cover reaches), the rectangle round what it shows; and the
//!    face's own rings with each run of covered segments replaced by the corner its owned
//!    lines meet at, or by a chord reaching a pixel under the cover;
//! 3. each candidate is accepted only by [`check::certify_completion`], the painter-interval
//!    check, and only when it writes fewer numbers than the face does now
//!    ([`check::gate_count`]).
//!
//! A completed face is written from its completion and not underlapped: its edge already
//! lies under what covers it. Everything else is as before.
//!
//! **Where it sits.** Inside [`crate::emit::emit_color`], after the first writing pass (which
//! fixes the paint ranks) and before the seams: Quality mode, unless `INKVEC_COMPLETION=0`.
//!
//! Not from the literature in this form; the closest are layered vectorisers that recover
//! occluded shapes by generative inpainting (LayerPeeler, AmodalSVG; `docs/DESIGN.md` §2.4),
//! which this is not: no pixel anyone can see is invented, by the theorem.

mod amodal;
mod check;
mod region;
mod shape;

use std::collections::HashMap;

use inkvec_core::Point;
use inkvec_fit::curves::Segment;
use inkvec_fit::primitives::{PrimitiveFit, PrimitiveKind};
use inkvec_fit::FittedPath;

use crate::faces::FaceRings;
use crate::pathdata::{fmt_segments_certified, ring_to_segments};
pub(crate) use check::gate_count;
pub(crate) use shape::flatten_segment;
use region::{Region, Rule};
pub(crate) use shape::{EndCap, JoinKind};

/// How far a completed edge first tries to reach under its cover, px: a pixel, so the
/// cover's anti-aliased pixels have the completed face under them and not the ground.
pub(crate) const REACH: f64 = 1.0;

/// The cover shrunk by this much, px, before it bounds a completion: none, the exact
/// interval (measured against 0.5 px in phase 2 of chain R: no gain at any condition).
const MARGIN: f64 = 0.0;

/// How far around a face the cover is read, px.
const PAD: f64 = 8.0;

/// How far around what one run's replacement changes it is judged, px: past the reach and
/// the junction taper of the lower bound.
const WINDOW: f64 = 3.0;

/// Whether every candidate's verdict is printed (`INKVEC_COMPLETION_DEBUG=2`; `1` prints
/// one summary line per trace).
fn trace() -> bool {
    inkvec_core::env::number("INKVEC_COMPLETION_DEBUG").is_some_and(|v| v >= 2.0)
}

/// Whether the stage runs: on, unless `INKVEC_COMPLETION=0` (the A/B switch).
pub(crate) fn enabled() -> bool {
    inkvec_core::env::number("INKVEC_COMPLETION").is_none_or(|v| v != 0.0)
}

/// A stroke painted over every face ([`crate::ribbons`]): its centrelines, width and ends.
#[derive(Clone, Debug)]
pub(crate) struct StrokeShape {
    /// Centrelines, px.
    pub(crate) lines: Vec<FittedPath>,
    /// Closed primitive centrelines (a stroked circle or rectangle), px.
    pub(crate) prims: Vec<PrimitiveKind>,
    /// `stroke-width`, px.
    pub(crate) width: f64,
    /// How open ends are drawn.
    pub(crate) cap: EndCap,
    /// How pieces meet.
    pub(crate) join: JoinKind,
}

/// What the stage reads, per face where indexed by face.
pub(crate) struct Input<'a> {
    /// The rings of each face, as walks over shared edges.
    pub(crate) order: &'a [FaceRings],
    /// The fitted curve of each edge.
    pub(crate) fitted: &'a [FittedPath],
    /// Per edge, the primitive the whole edge fitted, when it did.
    pub(crate) prims: &'a [Option<PrimitiveFit>],
    /// Per face, the rings it draws (its outline).
    pub(crate) outer: &'a [Vec<usize>],
    /// Per face, the faces punched out of it.
    pub(crate) holes: &'a [Vec<usize>],
    /// Per face, its paint rank in the first writing pass; `None` when not painted.
    pub(crate) rank: &'a [Option<usize>],
    /// Per face, whether it paints opaque everywhere it paints (it can cover).
    pub(crate) covers: &'a [bool],
    /// Per face, whether it may be completed (opaque, written from its own rings, nothing
    /// punched out of it).
    pub(crate) candidate: &'a [bool],
    /// Per face, the gate's count of the element it is written as now.
    pub(crate) cost_now: &'a dyn Fn(usize) -> f64,
    /// Strokes painted over every face.
    pub(crate) strokes: &'a [StrokeShape],
    /// The faces those strokes are written for: their regions in the map lie above every
    /// face, though the stroke drawn for one may be narrower than its region.
    pub(crate) stroke_faces: &'a [usize],
    /// Decimals per written coordinate.
    pub(crate) decimals: usize,
    /// The image's frame, `(x0, y0, x1, y1)` in the faces' coordinates, when known: no
    /// completion may fill it ([`CANVAS_NEAR`]).
    pub(crate) canvas: Option<(f64, f64, f64, f64)>,
}

/// How close to the canvas's edge, as a share of its side, a completed shape counts as
/// filling it ([`complete_face`] refuses those): 2 %, so a logo that touches the frame on one
/// side and comes within a few pixels of it on the others is not made the page.
const CANVAS_NEAR: f64 = 0.02;

/// Whether every ring face `f` draws is one edge fitted by a primitive.
fn is_primitive_face(inp: &Input, f: usize) -> bool {
    let Some(rings) = inp.order.get(f) else {
        return false;
    };
    let outer = &inp.outer[f];
    !outer.is_empty()
        && outer.iter().all(|&k| {
            let ring = &rings[k];
            ring.len() == 1 && inp.prims.get(ring[0].0).and_then(|p| p.as_ref()).is_some()
        })
}

/// A completed face's new shape.
#[derive(Clone, Debug)]
pub(crate) enum Shape {
    /// One primitive element.
    Prim(PrimitiveKind),
    /// Path data.
    Path(String),
}

/// One face's completion, with the gate's count before and after.
#[derive(Clone, Debug)]
pub(crate) struct Completion {
    pub(crate) shape: Shape,
    pub(crate) before: f64,
    pub(crate) after: f64,
    /// Which candidate won: `circle`, `ellipse`, `rect`, or for a path the replacements its
    /// runs took (`corner`, `corner-cut`, `chord`, `offset`, `bulge`, `bridge`), joined by `+`.
    pub(crate) kind: String,
}

/// The region a face is written as now: its outline rings, its punched holes cut out.
fn face_region(inp: &Input, f: usize) -> Region {
    let mut polys = face_rings(inp, f);
    for &c in &inp.holes[f] {
        polys.extend(face_rings(inp, c));
    }
    Region::from_polygons(&polys, Rule::EvenOdd)
}

/// The region a face holds in the map: every ring of it by parity, so the faces nested in it
/// are not part of it (as against [`face_region`], what it is drawn as).
fn map_region(inp: &Input, f: usize) -> Region {
    let n = inp.order.get(f).map_or(0, Vec::len);
    Region::from_polygons(&rings_of(inp, f, 0..n), Rule::EvenOdd)
}

/// The closed polygons of a face's outline rings.
fn face_rings(inp: &Input, f: usize) -> Vec<Vec<Point>> {
    rings_of(inp, f, inp.outer[f].iter().copied())
}

/// The closed polygons of rings `ks` of face `f`.
fn rings_of(inp: &Input, f: usize, ks: impl Iterator<Item = usize>) -> Vec<Vec<Point>> {
    let Some(rings) = inp.order.get(f) else {
        return Vec::new();
    };
    ks.filter(|&k| k < rings.len())
        .filter_map(|k| {
            let ring = &rings[k];
            if ring.len() == 1 {
                if let Some(pf) = inp.prims.get(ring[0].0).and_then(|p| p.as_ref()) {
                    return Some(shape::flatten_primitive(&pf.kind));
                }
            }
            let (start, segs) = ring_to_segments(ring, inp.fitted);
            if segs.is_empty() {
                return None;
            }
            let mut pts = shape::flatten_path(&FittedPath {
                start,
                segments: segs,
                closed: true,
            });
            if pts.len() > 1 && pts.first() == pts.last() {
                pts.pop();
            }
            (pts.len() >= 3).then_some(pts)
        })
        .collect()
}

/// Everything the strokes paint.
fn stroke_cover(strokes: &[StrokeShape]) -> Region {
    let mut all = Region::empty();
    for s in strokes {
        let mut band = shape::stroke_band(&s.lines, s.width, s.cap, s.join);
        for p in &s.prims {
            let mut pts = shape::flatten_primitive(p);
            if let Some(&first) = pts.first() {
                pts.push(first);
            }
            let path = FittedPath {
                start: pts[0],
                segments: pts[1..].iter().map(|&q| Segment::Line(q)).collect(),
                closed: true,
            };
            band = band.union(&shape::stroke_band(
                &[path],
                s.width,
                s.cap,
                JoinKind::Round,
            ));
        }
        all = all.union(&band);
    }
    all
}

/// How far a completion must reach under its cover wherever the face meets it, px: the
/// half pixel the underlap of [`crate::seams`] reaches, so a completed face, which the
/// underlap no longer moves, keeps the ground out of the cover's anti-aliased edge.
pub(crate) const UNDER: f64 = 0.5;

/// Over how many pixels from a junction the reach under the cover ramps up to [`UNDER`]:
/// where the face, its cover and a third paint meet, the reach tapers to nothing, as the
/// underlap's does over the same distance (`crate::seams`'s taper).
const TAPER: f64 = 12.0;

/// Steps of the ramp in [`required_region`].
const RAMP: usize = 4;

/// The region a completion of a face that shows `v` must cover: what it shows, and the
/// cover `u` within [`UNDER`] of it, the reach ramping from nothing at a third paint to
/// [`UNDER`] at [`TAPER`] from it (in [`RAMP`] steps). The lower end of the interval,
/// raised from `V` so that no completion opens a seam where the face meets what is painted
/// over it, and no higher than the underlap it replaces.
pub(crate) fn required_region(v: &Region, u: &Region) -> Region {
    let third = v.dilate(UNDER).minus(v).minus(u);
    let mut need = v.clone();
    for k in 1..=RAMP {
        let s = k as f64 / RAMP as f64;
        let reach = v.dilate(UNDER * s).intersect(u);
        need = need.union(&reach.minus(&third.dilate(TAPER * s)));
    }
    need
}

/// The region a completion of a face that shows `v` may reach: what it shows and the cover
/// `u`, `V ∪ U` (the face as written now lies in it). With a margin `m > 0`, the cover only
/// where it is at least `m` from a third paint: `V ∪ (V ∪ U) ⊖ m`. Shrinking `V ∪ U` and
/// not `U` alone keeps the boundary between the face and its cover inside, so a completion
/// may run along it.
pub(crate) fn allowed_region(e_now: &Region, v: &Region, u: &Region, m: f64) -> Region {
    if m <= 0.0 {
        return e_now.union(u).union(v);
    }
    v.union(&e_now.union(u).erode(m))
}

/// Completes every face it can; returns the completed faces.
#[cfg(test)]
pub(crate) fn complete(inp: &Input) -> HashMap<usize, Completion> {
    complete_report(inp).0
}

/// [`complete`], and the faces it tried: those with something painted over them that were
/// candidates. A tried face missing from the completions was refused (no candidate was
/// cheaper and certified).
pub(crate) fn complete_report(inp: &Input) -> (HashMap<usize, Completion>, Vec<usize>) {
    let n = inp.order.len();
    let mut out = HashMap::new();
    let mut tried = Vec::new();
    let mut painted: Vec<usize> = (0..n)
        .filter(|&f| inp.rank.get(f).copied().flatten().is_some())
        .collect();
    if painted.is_empty() {
        return (out, tried);
    }
    // From the top down, with the running union of everything above.
    painted.sort_by_key(|&f| std::cmp::Reverse(inp.rank[f]));
    let regions: HashMap<usize, Region> =
        painted.iter().map(|&f| (f, face_region(inp, f))).collect();
    let mut above = stroke_cover(inp.strokes);
    // What the faces above cover in the map, as against what they paint (`above`): where
    // the two differ next to a face, its underlap painted the gap, and so must its completion.
    let mut map_above = inp
        .stroke_faces
        .iter()
        .fold(Region::empty(), |acc, &s| acc.union(&map_region(inp, s)));
    // Every painted face's region in the map, to tell a seam only one face borders from one
    // at a junction.
    let maps: HashMap<usize, Region> = painted.iter().map(|&f| (f, map_region(inp, f))).collect();
    let all_faces = maps.values().fold(Region::empty(), |acc, r| acc.union(r));
    let mut i = 0;
    while i < painted.len() {
        let r = inp.rank[painted[i]];
        let mut j = i;
        while j < painted.len() && inp.rank[painted[j]] == r {
            j += 1;
        }
        for &f in &painted[i..j] {
            if inp.candidate.get(f).copied().unwrap_or(false) {
                if let Some(attempt) =
                    complete_face(inp, f, &regions[&f], &above, &map_above, &all_faces)
                {
                    tried.push(f);
                    if let Some(c) = attempt {
                        out.insert(f, c);
                    }
                }
            }
        }
        for &f in &painted[i..j] {
            if inp.covers.get(f).copied().unwrap_or(false) {
                above = above.union(&regions[&f]);
                map_above = map_above.union(&maps[&f]);
            }
        }
        i = j;
    }
    (out, tried)
}

/// The cheapest certified completion of face `f`, written now as `e_now`, under `above`.
fn complete_face(
    inp: &Input,
    f: usize,
    e_now: &Region,
    above: &Region,
    map_above: &Region,
    all_faces: &Region,
) -> Option<Option<Completion>> {
    let (x0, y0, x1, y1) = e_now.bbox()?;
    let u = above.crop(x0 - PAD, y0 - PAD, x1 + PAD, y1 + PAD);
    if u.is_empty() || e_now.dilate(0.75).intersect(&u).area() < 0.5 {
        return None;
    }
    let crop = (x0 - PAD, y0 - PAD, x1 + PAD, y1 + PAD);
    let v = shown(f, e_now, &u, map_above, all_faces, crop);
    if v.area() < 1.0 {
        return None;
    }
    let h = allowed_region(e_now, &v, &u, MARGIN);
    let l = required_region(&v, &u);
    let hb = h.bbox()?;
    let before = (inp.cost_now)(f);
    let mut best: Option<Completion> = None;
    // A face written as a primitive gets no underlap, so a tie buys it nothing.
    let prim_now = is_primitive_face(inp, f);
    // Never the whole canvas: a face completed to the frame becomes the page, and which face
    // is the page (and whether the artist drew one at all) is the emitter's decision, not a
    // completion's. On an opaque intake a logo touching the frame was otherwise completed to
    // a black canvas with the white page painted over it in pieces.
    let canvas = inp.canvas;
    let fills_canvas = |shape: &Shape, region: &Region| -> bool {
        if let Shape::Prim(PrimitiveKind::RoundRect { rx, .. }) = shape {
            if *rx > 2.0 {
                return false;
            }
        }
        match (canvas, region.bbox()) {
            (Some(c), Some(r)) => {
                let near = CANVAS_NEAR * (c.2 - c.0).max(c.3 - c.1);
                r.0 <= c.0 + near && r.1 <= c.1 + near && r.2 >= c.2 - near && r.3 >= c.3 - near
            }
            _ => false,
        }
    };
    let mut consider = |shape: Shape, kind: &str, after: f64, allow: f64, region: &Region| {
        // Never more than the face writes now. A tie is kept: the completed face reaches under
        // its cover and is spared the underlap, which only adds numbers.
        if after > before + allow
            || (prim_now && after >= before)
            || best.as_ref().is_some_and(|b| b.after <= after)
            || fills_canvas(&shape, region)
        {
            return;
        }
        // The solver proposes only what its own measure passes; the checker decides.
        let m = check::measure(&l, region, &h);
        let certified = m.holds() && check::certify_completion(&l, region, &h);
        if trace() {
            eprintln!(
                "layers face {f}: {} -> {after}: lost {:.3} spilled {:.3} certified {certified}",
                match &shape {
                    Shape::Prim(k) => format!("{k:?}").chars().take(140).collect::<String>(),
                    Shape::Path(_) => "path".to_string(),
                },
                m.lost,
                m.spilled
            );
        }
        if certified {
            best = Some(Completion {
                shape,
                before,
                after,
                kind: kind.to_string(),
            });
        }
    };

    // Primitives through the boundary the face owns.
    for (kind, name, cost, reg) in round_shapes(&owned_points(inp, f, &u), hb) {
        consider(Shape::Prim(kind), name, cost, 2.0, &reg);
    }
    for (kind, reg) in rects(&face_rings(inp, f), &l, &v, hb) {
        consider(Shape::Prim(kind), "rect", 6.0, 2.0, &reg);
    }
    // The face's own rings with the covered runs replaced.
    let simplified = simplified_rings(inp, f, e_now, &u, &l, &h, hb);
    if let Some((d, reg, allow, kinds)) = &simplified {
        consider(Shape::Path(d.clone()), kinds, gate_count(d), *allow, reg);
    }
    if inkvec_core::env::number("INKVEC_COMPLETION_DUMP").is_some_and(|x| x as usize == f) {
        dump(
            f,
            &[
                (&u, [90, 90, 200]),
                (&v, [200, 200, 90]),
                (&l.minus(&v), [90, 200, 90]),
            ],
            simplified.as_ref().map(|s| &s.1),
            (x0 - PAD, y0 - PAD, x1 + PAD, y1 + PAD),
        );
    }
    Some(best)
}

/// What face `f` shows, written now as `e_now` under its cover `u`: its own region outside
/// the cover, and the seam between its region and a cover drawn narrower than the face
/// above's region in the map, where the face's underlap paints it today. As the underlap
/// does, the reach into the seam tapers off towards any other face over [`TAPER`]: at a
/// junction of three paints, nothing.
fn shown(
    f: usize,
    e_now: &Region,
    u: &Region,
    map_above: &Region,
    all_faces: &Region,
    crop: (f64, f64, f64, f64),
) -> Region {
    let seam = map_above
        .crop(crop.0, crop.1, crop.2, crop.3)
        .minus(u)
        .minus(e_now);
    let others = all_faces
        .crop(
            crop.0 - TAPER,
            crop.1 - TAPER,
            crop.2 + TAPER,
            crop.3 + TAPER,
        )
        .minus(e_now)
        .minus(map_above);
    let v0 = e_now.minus(u);
    let mut gap = Region::empty();
    if !seam.is_empty() {
        for k in 1..=RAMP {
            let s = k as f64 / RAMP as f64;
            let reach = e_now.dilate(UNDER * s).intersect(&seam);
            gap = gap.union(&reach.minus(&others.dilate(TAPER * s)));
        }
    }
    if trace() && !gap.is_empty() {
        eprintln!(
            "layers face {f}: seam gap area {:.3} box {:?}; others empty {}",
            gap.area(),
            gap.bbox(),
            others.is_empty()
        );
    }
    v0.union(&gap)
}

/// The circles, then the ellipses, through the boundary a face owns, each at its fit and
/// grown by [`REACH`] and half a pixel, with the numbers each writes: (shape, kind, cost,
/// its region within `hb`).
fn round_shapes(
    owned: &[Point],
    hb: (f64, f64, f64, f64),
) -> Vec<(PrimitiveKind, &'static str, f64, Region)> {
    let mut out = Vec::new();
    if owned.len() < 8 {
        return out;
    }
    let sigma = vec![0.05; owned.len()];
    let mut add = |kind: PrimitiveKind, name: &'static str, cost: f64| {
        if let Some(reg) = bounded_region(&[shape::flatten_primitive(&kind)], hb) {
            out.push((kind, name, cost, reg));
        }
    };
    if let Some(c) = inkvec_fit::primitives::fit_circle(owned, &sigma) {
        for e in [REACH, 0.5, 0.0] {
            add(PrimitiveKind::Circle { c: c.c, r: c.r + e }, "circle", 3.0);
        }
    }
    if let Some(el) = inkvec_fit::primitives::fit_ellipse(owned, &sigma) {
        for e in [REACH, 0.5, 0.0] {
            let kind = PrimitiveKind::Ellipse {
                c: el.c,
                rx: el.rx + e,
                ry: el.ry + e,
                angle: el.angle,
            };
            add(kind, "ellipse", 4.0);
        }
    }
    if let Some(rr) = inkvec_fit::primitives::fit_round_rect(owned, &sigma, None) {
        if rr.rx > 0.5 && rr.w > 2.0 && rr.h > 2.0 {
            for e in [REACH, 0.5, 0.0] {
                let kind = PrimitiveKind::RoundRect {
                    x: rr.x - e,
                    y: rr.y - e,
                    w: rr.w + 2.0 * e,
                    h: rr.h + 2.0 * e,
                    rx: (rr.rx + e).min(0.5 * (rr.w + 2.0 * e).min(rr.h + 2.0 * e)),
                };
                add(kind, "round_rect", 6.0);
            }
        }
    }
    out
}

/// The rectangles round what a face shows, with their regions within `hb`.
fn rects(
    rings: &[Vec<Point>],
    l: &Region,
    v: &Region,
    hb: (f64, f64, f64, f64),
) -> Vec<(PrimitiveKind, Region)> {
    let mut out = Vec::new();
    // The rectangle round what the face shows. A region's box is exact across a scan line
    // but known along it only to a line's spacing, so first each side is put on the face's
    // own geometry when a vertex lies that close, then on the box as sampled.
    // The box of the lower bound comes first: what the face shows with its reach under the
    // cover, and nothing round the sides that meet no cover.
    let pts: Vec<Point> = rings.iter().flatten().copied().collect();
    let snap = |t: f64, of: fn(&Point) -> f64| -> f64 {
        pts.iter()
            .map(of)
            .filter(|q| (q - t).abs() <= region::DY)
            .min_by(|a, b| (a - t).abs().total_cmp(&(b - t).abs()))
            .unwrap_or(t)
    };
    for (b, grow) in [(l.bbox(), &[0.0][..]), (v.bbox(), &[REACH, 0.5, 0.0][..])] {
        let Some((bx0, by0, bx1, by1)) = b else {
            continue;
        };
        let snapped = (
            snap(bx0, |q| q.x),
            snap(by0, |q| q.y),
            snap(bx1, |q| q.x),
            snap(by1, |q| q.y),
        );
        for (vx0, vy0, vx1, vy1) in [snapped, (bx0, by0, bx1, by1)] {
            let mut rxs = vec![0.0];
            let max_rx = 0.5 * (vx1 - vx0).min(vy1 - vy0);
            for p in &pts {
                if (p.y - vy0).abs() <= 1.0 || (p.y - vy1).abs() <= 1.0 {
                    let d0 = p.x - vx0;
                    if d0 > 2.0 && d0 < max_rx {
                        rxs.push(d0);
                    }
                    let d1 = vx1 - p.x;
                    if d1 > 2.0 && d1 < max_rx {
                        rxs.push(d1);
                    }
                }
                if (p.x - vx0).abs() <= 1.0 || (p.x - vx1).abs() <= 1.0 {
                    let d0 = p.y - vy0;
                    if d0 > 2.0 && d0 < max_rx {
                        rxs.push(d0);
                    }
                    let d1 = vy1 - p.y;
                    if d1 > 2.0 && d1 < max_rx {
                        rxs.push(d1);
                    }
                }
            }
            rxs.sort_by(|a, b| a.total_cmp(b));
            rxs.dedup_by(|a, b| (*a - *b).abs() <= 1.0);

            for rx in rxs {
                for &e in grow {
                    let kind = PrimitiveKind::RoundRect {
                        x: vx0 - e,
                        y: vy0 - e,
                        w: vx1 - vx0 + 2.0 * e,
                        h: vy1 - vy0 + 2.0 * e,
                        rx: if rx > 0.0 { (rx + e).min(max_rx) } else { 0.0 },
                    };
                    if let Some(reg) = bounded_region(&[shape::flatten_primitive(&kind)], hb) {
                        out.push((kind, reg));
                    }
                }
            }
        }
    }
    out
}

/// Debugging (`INKVEC_COMPLETION_DUMP=<face>`): the regions as colours, the candidate's edge in
/// red, eight pixels per pixel, written to `layers-<face>.ppm` in the working directory.
fn dump(f: usize, layers: &[(&Region, [u8; 3])], cand: Option<&Region>, b: (f64, f64, f64, f64)) {
    const S: f64 = 8.0;
    let (w, h) = (
        ((b.2 - b.0) * S) as usize + 1,
        ((b.3 - b.1) * S) as usize + 1,
    );
    if w * h > 40_000_000 {
        return;
    }
    let mut img = vec![[255u8, 255, 255]; w * h];
    let inside = |r: &Region, x: f64, y: f64| r.contains(Point::new(x, y));
    for py in 0..h {
        for px in 0..w {
            let (x, y) = (b.0 + px as f64 / S, b.1 + py as f64 / S);
            for (r, c) in layers {
                if inside(r, x, y) {
                    img[py * w + px] = *c;
                }
            }
            if let Some(c) = cand {
                let here = inside(c, x, y);
                let right = inside(c, x + 1.0 / S, y);
                let down = inside(c, x, y + 1.0 / S);
                if here != right || here != down {
                    img[py * w + px] = [220, 30, 30];
                }
            }
        }
    }
    let mut out = format!("P6\n{w} {h}\n255\n").into_bytes();
    out.extend(img.iter().flatten());
    let _ = std::fs::write(format!("layers-{f}.ppm"), out);
}

/// The region of `polys`, or `None` when they leave the box `hb` (the allowed region's) by
/// more than the check's slack: such a shape spills for certain, and a primitive fitted to
/// nearly straight points can be large enough to exhaust memory as a region.
fn bounded_region(polys: &[Vec<Point>], hb: (f64, f64, f64, f64)) -> Option<Region> {
    let s = check::LINE_SLACK + region::DY;
    let inside = polys.iter().flatten().all(|p| {
        p.x.is_finite()
            && p.y.is_finite()
            && p.x >= hb.0 - s
            && p.x <= hb.2 + s
            && p.y >= hb.1 - s
            && p.y <= hb.3 + s
    });
    inside.then(|| Region::from_polygons(polys, Rule::EvenOdd))
}

/// Points of the face's outline that no cover reaches within [`REACH`]: the boundary it
/// owns, through which a primitive completion must pass.
fn owned_points(inp: &Input, f: usize, u: &Region) -> Vec<Point> {
    let near = u.dilate(REACH);
    let mut pts: Vec<Point> = face_rings(inp, f)
        .into_iter()
        .flatten()
        .filter(|&p| !near.contains(p))
        .collect();
    // Evenly thinned, so a long straight run does not outweigh a curved one.
    if pts.len() > 400 {
        let step = pts.len() as f64 / 400.0;
        pts = (0..400).map(|i| pts[(i as f64 * step) as usize]).collect();
    }
    pts
}

/// One replacement of a run: the ring with it, the allowance it spends (numbers the
/// underlap would have added), and what kind of replacement it is.
type Option3 = (CycRing, f64, &'static str);

/// A ring as cyclic vertices and the segment leaving each one.
#[derive(Clone)]
struct CycRing {
    verts: Vec<Point>,
    segs: Vec<Segment>,
    /// Covered by something painted over the face, and not yet tried.
    covered: Vec<bool>,
}

impl CycRing {
    fn len(&self) -> usize {
        self.verts.len()
    }

    /// The segment leaving vertex `i`, re-targeted to end at vertex `i + 1`.
    fn seg(&self, i: usize) -> Segment {
        let to = self.verts[(i + 1) % self.len()];
        match self.segs[i] {
            Segment::Line(_) => Segment::Line(to),
            Segment::Cubic(a, b, _) => Segment::Cubic(a, b, to),
            Segment::Arc {
                rx,
                ry,
                phi,
                large_arc,
                sweep,
                ..
            } => Segment::Arc {
                rx,
                ry,
                phi,
                large_arc,
                sweep,
                end: to,
            },
        }
    }

    fn polygon(&self) -> Vec<Point> {
        let mut pts = Vec::new();
        for i in 0..self.len() {
            if i == 0 {
                pts.push(self.verts[0]);
            }
            shape::flatten_segment(self.verts[i], &self.seg(i), &mut pts);
        }
        if pts.len() > 1 && pts.first() == pts.last() {
            pts.pop();
        }
        pts
    }

    /// Path data, closed by `Z`: a final line back to the start is left to the `Z`.
    fn d(&self, decimals: usize, out: &mut String) {
        let mut segs: Vec<Segment> = (0..self.len()).map(|i| self.seg(i)).collect();
        if matches!(segs.last(), Some(Segment::Line(_))) {
            segs.pop();
        }
        fmt_segments_certified(self.verts[0], &segs, decimals, out);
    }
}

/// The face's outline rings with each run of covered segments replaced by a cheaper piece
/// that keeps the face within its interval: the corner its owned neighbours meet at, else a
/// chord a margin under the cover, else a chord at the run's ends. Each replacement is kept
/// only when the whole face still passes the check. `None` when no ring changed, or when a
/// ring is a primitive.
fn simplified_rings(
    inp: &Input,
    f: usize,
    e_now: &Region,
    u: &Region,
    v: &Region,
    h: &Region,
    hb: (f64, f64, f64, f64),
) -> Option<(String, Region, f64, String)> {
    let rings = inp.order.get(f)?;
    let mut cyc: Vec<CycRing> = Vec::new();
    for &k in &inp.outer[f] {
        let ring = &rings[k];
        if ring.len() == 1 && inp.prims.get(ring[0].0).and_then(|p| p.as_ref()).is_some() {
            return None;
        }
        let (start, mut segs) = ring_to_segments(ring, inp.fitted);
        if segs.len() < 2 {
            return None;
        }
        if segs.last().map(|s| s.end().dist(start)).unwrap_or(0.0) > 1e-6 {
            segs.push(Segment::Line(start));
        }
        let mut verts = vec![start];
        for s in &segs[..segs.len() - 1] {
            verts.push(s.end());
        }
        let covered = (0..segs.len())
            .map(|i| segment_covered(verts[i], &segs[i], e_now, u))
            .collect();
        cyc.push(CycRing {
            verts,
            segs,
            covered,
        });
    }
    let region_of = |cyc: &[CycRing]| -> Option<Region> {
        let polys: Vec<Vec<Point>> = cyc.iter().map(CycRing::polygon).collect();
        bounded_region(&polys, hb)
    };
    // Each run is judged in a window round what it changes: the face's other runs still lie
    // on their cover's edge until their own turn, and would fail the reach of the lower
    // bound anywhere. The whole face is certified once at the end, by the caller.
    let mut changed = false;
    let mut allowance = 0.0;
    let mut kinds: Vec<&'static str> = Vec::new();
    let mut current = region_of(&cyc)?;
    for r in 0..cyc.len() {
        while let Some((a, b)) = next_run(&cyc[r]) {
            // Whatever happens, this run has been tried; the options inherit that, so one
            // that keeps some of the run's segments does not hand them back untried.
            mark_tried(&mut cyc[r], a, b);
            let is_collinear = is_run_collinear(&cyc[r], a, b);
            let prev = (a + cyc[r].len() - 1) % cyc[r].len();
            let next = (b + 1) % cyc[r].len();
            let both_lines = matches!(cyc[r].segs[prev], Segment::Line(_))
                && matches!(cyc[r].segs[next], Segment::Line(_));
            let mut options = Vec::new();
            if both_lines {
                options.extend(corner_cuts(&cyc[r], a, b));
                options.extend(corners(&cyc[r], a, b));
                if !is_collinear {
                    options.extend(smooth_continuations(&cyc[r], a, b));
                }
            } else {
                if !is_collinear {
                    options.extend(smooth_continuations(&cyc[r], a, b));
                }
                options.extend(corner_cuts(&cyc[r], a, b));
                options.extend(corners(&cyc[r], a, b));
            }
            if is_collinear {
                options.extend(smooth_continuations(&cyc[r], a, b));
                options.extend(chords(&cyc[r], a, b));
                options.extend(bridges(&cyc[r], a, b));
            } else {
                options.extend(bridges(&cyc[r], a, b));
                options.extend(chords(&cyc[r], a, b));
            }
            options.extend(bulges(&cyc[r], a, b, e_now));
            options.extend(offset_run(&cyc[r], a, b, e_now).map(|o| (o, 0.0, "offset")));
            // The lower bound along this run: the band round its own geometry. The face's
            // other runs keep their own reach to meet, in their own turn.
            let band = run_band(&cyc[r], a, b);
            let need = v.intersect(&band);
            let try_options = |opts: Vec<Option3>,
                                   cyc: &mut Vec<CycRing>,
                                   current: &mut Region,
                                   allowance: &mut f64,
                                   changed: &mut bool,
                                   kinds: &mut Vec<&'static str>|
             -> bool {
                for (opt, extra, what) in opts {
                    let mut trial = cyc.clone();
                    trial[r] = opt;
                    let Some(reg) = region_of(&trial) else {
                        continue;
                    };
                    let Some((wx0, wy0, wx1, wy1)) =
                        reg.minus(current).union(&current.minus(&reg)).bbox()
                    else {
                        continue;
                    };
                    let w = WINDOW;
                    let crop = |x: &Region| x.crop(wx0 - w, wy0 - w, wx1 + w, wy1 + w);
                    let verdict = check::Interval {
                        lost: need.minus(&reg).widest_line(),
                        spilled: crop(&reg).minus(&crop(h)).widest_line(),
                    };
                    if trace() {
                        eprintln!(
                            "layers face {f} ring {r} run {a}..={b}: lost {:.3} spilled {:.3}",
                            verdict.lost, verdict.spilled
                        );
                    }
                    if verdict.holds() {
                        *cyc = trial;
                        *current = reg;
                        *allowance += extra;
                        *changed = true;
                        if !kinds.contains(&what) {
                            kinds.push(what);
                        }
                        return true;
                    }
                }
                false
            };
            // Try cheap geometric candidates first; only invoke self-similar Repeat / optional
            // neural amodal completer lazily when all cheap rules failed on a non-collinear run.
            if !try_options(
                options,
                &mut cyc,
                &mut current,
                &mut allowance,
                &mut changed,
                &mut kinds,
            ) && !is_collinear
            {
                let fallback = amodal::repeat_stretches(&cyc[r], a, b, u);
                let _ = try_options(
                    fallback,
                    &mut cyc,
                    &mut current,
                    &mut allowance,
                    &mut changed,
                    &mut kinds,
                );
            }
        }
    }
    if !changed {
        return None;
    }
    let mut d = String::new();
    for c in &cyc {
        c.d(inp.decimals, &mut d);
    }
    Some((d, region_of(&cyc)?, allowance, kinds.join("+")))
}

/// The band round run `a ..= b` of a ring: its own geometry widened by the reach and a scan
/// line, square at its ends.
fn run_band(c: &CycRing, a: usize, b: usize) -> Region {
    let n = c.len();
    let mut pts = vec![c.verts[a]];
    let mut i = a;
    loop {
        shape::flatten_segment(c.verts[i], &c.seg(i), &mut pts);
        if i == b {
            break;
        }
        i = (i + 1) % n;
    }
    let path = FittedPath {
        start: pts[0],
        segments: pts[1..].iter().map(|&p| Segment::Line(p)).collect(),
        closed: false,
    };
    shape::stroke_band(
        &[path],
        2.0 * (UNDER + region::DY),
        EndCap::Butt,
        JoinKind::Round,
    )
}

/// Run `a ..= b` moved [`UNDER`] under its cover, its ends kept: every interior vertex along
/// its outward normal, every cubic control point along its segment's. The underlap of
/// [`crate::seams`], done inside the completion, for a run nothing cheaper can replace. The
/// same segments, so the same numbers. `None` when the run holds an arc or nothing moves.
fn offset_run(c: &CycRing, a: usize, b: usize, e_now: &Region) -> Option<CycRing> {
    let n = c.len();
    let outward = |p: Point, q: Point| -> Option<Point> {
        let d = unit(Point::new(q.x - p.x, q.y - p.y))?;
        let nrm = Point::new(-d.y, d.x);
        let mid = Point::new(0.5 * (p.x + q.x), 0.5 * (p.y + q.y));
        let probe = Point::new(mid.x + 0.35 * nrm.x, mid.y + 0.35 * nrm.y);
        Some(if e_now.contains(probe) {
            Point::new(-nrm.x, -nrm.y)
        } else {
            nrm
        })
    };
    let mut out = c.clone();
    let mut moved = false;
    let mut i = a;
    loop {
        let (p, q) = (c.verts[i], c.verts[(i + 1) % n]);
        match c.segs[i] {
            Segment::Arc { .. } => return None,
            Segment::Cubic(c1, c2, e) => {
                let nrm = outward(p, q)?;
                let mv = |x: Point| Point::new(x.x + UNDER * nrm.x, x.y + UNDER * nrm.y);
                out.segs[i] = Segment::Cubic(mv(c1), mv(c2), e);
                moved = true;
            }
            Segment::Line(_) => {}
        }
        if i == b {
            break;
        }
        // The vertex between segment i and segment i + 1 is interior to the run.
        let j = (i + 1) % n;
        let (n0, n1) = (outward(p, q), outward(q, c.verts[(j + 1) % n]));
        if let (Some(n0), Some(n1)) = (n0, n1) {
            if let Some(m) = unit(Point::new(n0.x + n1.x, n0.y + n1.y)) {
                out.verts[j] = Point::new(q.x + UNDER * m.x, q.y + UNDER * m.y);
                moved = true;
            }
        }
        i = j;
    }
    moved.then_some(out)
}

/// Whether segment `seg` from `a` lies along a cover: at its quarter points, the point a
/// third of a pixel off it on the side away from the face is under the cover.
fn segment_covered(a: Point, seg: &Segment, e_now: &Region, u: &Region) -> bool {
    let at = |t: f64| -> (Point, Point) {
        let p = point_on(a, seg, t);
        let q = point_on(a, seg, (t + 0.01).min(1.0));
        let o = point_on(a, seg, (t - 0.01).max(0.0));
        (p, Point::new(q.x - o.x, q.y - o.y))
    };
    [0.25, 0.5, 0.75].iter().all(|&t| {
        let (p, d) = at(t);
        let l = d.x.hypot(d.y);
        if l < 1e-12 {
            return false;
        }
        let n = Point::new(-d.y / l * 0.35, d.x / l * 0.35);
        let (p1, p2) = (
            Point::new(p.x + n.x, p.y + n.y),
            Point::new(p.x - n.x, p.y - n.y),
        );
        let (in1, in2) = (e_now.contains(p1), e_now.contains(p2));
        match (in1, in2) {
            (true, false) => u.contains(p2),
            (false, true) => u.contains(p1),
            _ => false,
        }
    })
}

/// The point at parameter `t` of segment `seg` starting at `a`.
fn point_on(a: Point, seg: &Segment, t: f64) -> Point {
    match *seg {
        Segment::Line(p) => Point::new(a.x + t * (p.x - a.x), a.y + t * (p.y - a.y)),
        Segment::Cubic(c1, c2, p) => inkvec_fit::curves::eval_cubic([a, c1, c2, p], t),
        Segment::Arc {
            rx,
            ry,
            phi,
            large_arc,
            sweep,
            end,
        } => {
            let f = inkvec_fit::curves::arc_ellipse_center(a, rx, ry, phi, large_arc, sweep, end);
            f.at(f.theta1 + f.delta * t)
        }
    }
}

/// The first run of covered, untried segments `a ..= b` (cyclic indices), with an
/// uncovered segment before it. `None` when there is none, or when every segment is
/// covered (a primitive completion's case).
fn next_run(c: &CycRing) -> Option<(usize, usize)> {
    let n = c.len();
    if c.covered.iter().all(|&x| x) {
        return None;
    }
    // Start the scan just after an uncovered segment, so no run wraps unseen.
    let s0 = c.covered.iter().position(|&x| !x)?;
    for o in 1..=n {
        let i = (s0 + o) % n;
        if c.covered[i] {
            let mut b = i;
            while c.covered[(b + 1) % n] && (b + 1) % n != i {
                b = (b + 1) % n;
            }
            return Some((i, b));
        }
    }
    None
}

/// Marks segments `a ..= b` tried.
fn mark_tried(c: &mut CycRing, a: usize, b: usize) {
    let n = c.len();
    let mut i = a;
    loop {
        c.covered[i] = false;
        if i == b {
            break;
        }
        i = (i + 1) % n;
    }
}

/// `c` without the run between segment `prev` and segment `next` (its interior vertices and
/// segments), with `mid` (vertices, each followed by a line) spliced in after the run's
/// first vertex, which becomes `new_a`; `new_b` takes the place of the vertex after it.
fn splice_run(
    c: &CycRing,
    prev: usize,
    next: usize,
    new_a: Point,
    mid: &[Point],
    new_b: Point,
) -> CycRing {
    let n = c.len();
    let mut verts = Vec::new();
    let mut segs = Vec::new();
    let mut covered = Vec::new();
    // Walk from `next` round to `prev`, then the replacement.
    let mut i = next;
    loop {
        verts.push(if i == next { new_b } else { c.verts[i] });
        segs.push(c.segs[i].clone());
        covered.push(c.covered[i]);
        if i == prev {
            break;
        }
        i = (i + 1) % n;
    }
    // Vertex a (moved) and the replacement's own vertices, joined by lines.
    verts.push(new_a);
    segs.push(Segment::Line(Point::new(0.0, 0.0)));
    covered.push(false);
    for &m in mid {
        verts.push(m);
        segs.push(Segment::Line(Point::new(0.0, 0.0)));
        covered.push(false);
    }
    // The last pushed line runs to `new_b`, the first vertex.
    CycRing {
        verts,
        segs,
        covered,
    }
}

/// Splicing a single smooth cubic segment across the covered run between `new_a` and `new_b`.
fn splice_cubic(
    c: &CycRing,
    prev: usize,
    next: usize,
    new_a: Point,
    c1: Point,
    c2: Point,
    new_b: Point,
) -> CycRing {
    let n = c.len();
    let mut verts = Vec::new();
    let mut segs = Vec::new();
    let mut covered = Vec::new();
    let mut i = next;
    loop {
        verts.push(if i == next { new_b } else { c.verts[i] });
        segs.push(c.segs[i].clone());
        covered.push(c.covered[i]);
        if i == prev {
            break;
        }
        i = (i + 1) % n;
    }
    verts.push(new_a);
    segs.push(Segment::Cubic(c1, c2, new_b));
    covered.push(false);
    CycRing {
        verts,
        segs,
        covered,
    }
}

/// A smooth G1 cubic continuation connecting the two ends of the covered run along their
/// tangent rays, as an artist draws the hidden part of a smooth shape.
fn smooth_continuations(c: &CycRing, a: usize, b: usize) -> Vec<Option3> {
    let n = c.len();
    let run_len = if b >= a { b - a + 1 } else { b + n - a + 1 };
    if run_len >= n {
        return Vec::new();
    }
    let prev = (a + n - 1) % n;
    let next = (b + 1) % n;
    let va = c.verts[a];
    let vb = c.verts[next];
    let (Some(ta), Some(tb)) = (tangent_at_end(c, prev), tangent_at_start(c, next)) else {
        return Vec::new();
    };
    let l = va.dist(vb);
    if l < 1e-4 {
        return Vec::new();
    }
    let mut out = Vec::new();
    for frac in [0.333, 0.25, 0.20, 0.15, 0.10, 0.40] {
        let h = l * frac;
        let c1 = Point::new(va.x + h * ta.x, va.y + h * ta.y);
        let c2 = Point::new(vb.x - h * tb.x, vb.y - h * tb.y);
        let r = splice_cubic(c, prev, next, va, c1, c2, vb);
        out.push((r, 2.0, "smooth_cont"));
    }
    // Asymmetric Euler spiral / biarc arms:
    let u = Point::new((vb.x - va.x) / l, (vb.y - va.y) / l);
    let cross_a = ta.x * u.y - ta.y * u.x;
    let cross_b = u.x * tb.y - u.y * tb.x;
    if (cross_a * cross_b > 0.0) && (cross_a.abs() + cross_b.abs() > 1e-4) {
        let sum = cross_a.abs() + cross_b.abs();
        for scale in [0.25, 0.5, 0.75, 1.0] {
            let d0 = (l * (2.0 / 3.0) * (cross_b.abs() / sum) * scale).clamp(0.05 * l, 1.5 * l);
            let d1 = (l * (2.0 / 3.0) * (cross_a.abs() / sum) * scale).clamp(0.05 * l, 1.5 * l);
            let c1 = Point::new(va.x + d0 * ta.x, va.y + d0 * ta.y);
            let c2 = Point::new(vb.x - d1 * tb.x, vb.y - d1 * tb.y);
            let r = splice_cubic(c, prev, next, va, c1, c2, vb);
            out.push((r, 2.0, "smooth_cont"));
        }
    }
    out
}

/// Whether the incoming and outgoing tangents at run `a ..= b` are collinear with the chord.
fn is_run_collinear(c: &CycRing, a: usize, b: usize) -> bool {
    let n = c.len();
    let prev = (a + n - 1) % n;
    let next = (b + 1) % n;
    let va = c.verts[a];
    let vb = c.verts[next];
    let chord = va.dist(vb);
    if chord < 1e-6 {
        return false;
    }
    let (Some(ta), Some(tb)) = (tangent_at_end(c, prev), tangent_at_start(c, next)) else {
        return false;
    };
    let u = Point::new((vb.x - va.x) / chord, (vb.y - va.y) / chord);
    let cross_a = (ta.x * u.y - ta.y * u.x).abs();
    let cross_b = (u.x * tb.y - u.y * tb.x).abs();
    let dot_a = ta.x * u.x + ta.y * u.y;
    let dot_b = tb.x * u.x + tb.y * u.y;
    cross_a < 0.02 && cross_b < 0.02 && dot_a > 0.98 && dot_b > 0.98
}

/// The corner where the owned lines on either side meet.
fn corners(c: &CycRing, a: usize, b: usize) -> Vec<Option3> {
    let n = c.len();
    let run_len = if b >= a { b - a + 1 } else { b + n - a + 1 };
    if run_len >= n {
        return Vec::new();
    }
    let run_cost: f64 = (0..run_len).map(|o| c.seg((a + o) % n).params()).sum();
    let prev = (a + n - 1) % n;
    let next = (b + 1) % n;
    let va = c.verts[a];
    let vb = c.verts[next];
    let mut out = Vec::new();

    let splice =
        |new_a: Point, mid: &[Point], new_b: Point| splice_run(c, prev, next, new_a, mid, new_b);

    let is_line = |i: usize| matches!(c.segs[i], Segment::Line(_));
    if is_line(prev) && is_line(next) && prev != next {
        let p0 = c.verts[prev];
        let q1 = c.verts[(next + 1) % n];
        if let Some((x, s, t)) = intersect(p0, va, vb, q1) {
            if s > 1.0 && t < 0.0 {
                let mut r = splice(x, &[], x);
                r.verts.pop();
                r.segs.pop();
                r.covered.pop();
                if run_cost > 0.0 {
                    out.push((r, 0.0, "corner"));
                }
            }
        }
    }
    out
}

/// A chord a margin under the cover, the owned lines extended to reach it; else a plain chord
/// between the run's ends.
fn chords(c: &CycRing, a: usize, b: usize) -> Vec<Option3> {
    let n = c.len();
    let run_len = if b >= a { b - a + 1 } else { b + n - a + 1 };
    if run_len >= n {
        return Vec::new();
    }
    let run_cost: f64 = (0..run_len).map(|o| c.seg((a + o) % n).params()).sum();
    let prev = (a + n - 1) % n;
    let next = (b + 1) % n;
    let va = c.verts[a];
    let vb = c.verts[next];
    let mut out = Vec::new();

    let splice =
        |new_a: Point, mid: &[Point], new_b: Point| splice_run(c, prev, next, new_a, mid, new_b);

    let is_line = |i: usize| matches!(c.segs[i], Segment::Line(_));
    for d in [REACH, 0.5 * REACH, 0.0] {
        if d == 0.0 && run_len == 1 && matches!(c.segs[a], Segment::Line(_)) {
            continue;
        }
        let ta = tangent_at_end(c, prev);
        let tb = tangent_at_start(c, next);
        let (Some(ta), Some(tb)) = (ta, tb) else {
            continue;
        };
        let new_a = Point::new(va.x + d * ta.x, va.y + d * ta.y);
        let new_b = Point::new(vb.x - d * tb.x, vb.y - d * tb.y);
        let mut mid = Vec::new();
        let a_vertex = if d > 0.0 && !is_line(prev) {
            mid.push(new_a);
            va
        } else {
            new_a
        };
        let b_vertex = if d > 0.0 && !is_line(next) {
            mid.push(new_b);
            vb
        } else {
            new_b
        };
        let r = splice(a_vertex, &mid, b_vertex);
        let new_cost: f64 = 2.0 * (mid.len() + 1) as f64;
        if new_cost <= run_cost {
            out.push((r, 0.0, "chord"));
        }
    }
    out
}

/// A straight run that continues its owned neighbours bulged under the cover by [`UNDER`].
fn bulges(c: &CycRing, a: usize, b: usize, e_now: &Region) -> Vec<Option3> {
    let n = c.len();
    let run_len = if b >= a { b - a + 1 } else { b + n - a + 1 };
    if run_len != 1 || !matches!(c.segs[a], Segment::Line(_)) {
        return Vec::new();
    }
    let prev = (a + n - 1) % n;
    let next = (b + 1) % n;
    let va = c.verts[a];
    let vb = c.verts[next];
    let mut out = Vec::new();

    let splice =
        |new_a: Point, mid: &[Point], new_b: Point| splice_run(c, prev, next, new_a, mid, new_b);

    let len = va.dist(vb);
    if let (Some(dir), Some(nrm)) = (
        unit(Point::new(vb.x - va.x, vb.y - va.y)),
        outward_normal(va, vb, e_now),
    ) {
        let at = |t: f64| {
            Point::new(
                va.x + t * dir.x + UNDER * nrm.x,
                va.y + t * dir.y + UNDER * nrm.y,
            )
        };
        out.push((splice(va, &[at(0.5 * len)], vb), 2.0, "bulge"));
        let t = TAPER.min(len / 3.0);
        if len > 2.0 * t {
            out.push((splice(va, &[at(t), at(len - t)], vb), 4.0, "bulge"));
        }
    }
    out
}

/// Corners a blur cut off, restored under the cover: each segment `k` of run `a ..= b`
/// between two lines is dropped, and the lines extended to meet, when they meet beyond the
/// end of the incoming one and before the start of the outgoing one. At an acute corner a
/// blur (anti-aliasing, a resampling filter, a lossy codec's) removes the tip, and the fit
/// writes the chamfer it leaves as one more segment; under a cover nobody can see the tip,
/// so the face takes the artist's corner back for free. First every such cut at once, then
/// each alone; each writes the numbers of the segments it drops fewer.
fn corner_cuts(c: &CycRing, a: usize, b: usize) -> Vec<Option3> {
    let n = c.len();
    let run_len = if b >= a { b - a + 1 } else { b + n - a + 1 };
    // The run's segments, by the vertex each starts at (indices shift as cuts are made).
    let starts: Vec<Point> = (0..run_len).map(|o| c.verts[(a + o) % n]).collect();
    let mut out = Vec::new();
    let mut all = c.clone();
    let mut cuts = 0;
    for &p in &starts {
        let Some(k) = all.verts.iter().position(|&q| q == p) else {
            continue;
        };
        if let Some(cut) = cut_corner(&all, k) {
            all = cut;
            cuts += 1;
        }
    }
    if cuts > 1 {
        out.push((all, 0.0, "corner-cut"));
    }
    for o in 0..run_len {
        if let Some(cut) = cut_corner(c, (a + o) % n) {
            out.push((cut, 0.0, "corner-cut"));
        }
    }
    out
}

/// One G1 cubic across run `a ..= b`, leaving its start along the incoming segment and
/// arriving at its end along the outgoing one: the boundary continued smoothly under the
/// cover between the two points where it goes under. The arms are tried as the circular
/// arc between the two tangents would set them, longer and shorter, and as the cubics whose
/// area and first moment match the run as it is now (`fit_cubic_moments`, the cubic that
/// hugs the cover's edge). Only when it writes no more numbers than the run.
fn bridges(c: &CycRing, a: usize, b: usize) -> Vec<Option3> {
    let n = c.len();
    let run_len = if b >= a { b - a + 1 } else { b + n - a + 1 };
    if run_len >= n {
        return Vec::new();
    }
    let run_cost: f64 = (0..run_len).map(|o| c.seg((a + o) % n).params()).sum();
    let extra = if run_cost < 6.0 { 6.0 - run_cost } else { 0.0 };
    let prev = (a + n - 1) % n;
    let next = (b + 1) % n;
    let (Some(ta), Some(tb)) = (tangent_at_end(c, prev), tangent_at_start(c, next)) else {
        return Vec::new();
    };
    let va = c.verts[a];
    let vb = c.verts[next];
    let chord = va.dist(vb);
    if chord < 1e-6 {
        return Vec::new();
    }
    // The turn between the two tangents, and the circular arc's arm for it.
    let turn = (ta.x * tb.y - ta.y * tb.x)
        .atan2(ta.x * tb.x + ta.y * tb.y)
        .abs();
    let arm = if turn < 1e-6 {
        chord / 3.0
    } else {
        chord * (2.0 / 3.0) * (turn / 4.0).tan() / (turn / 2.0).sin()
    };
    let mut arms: Vec<(f64, f64)> = [1.0, 1.25, 0.8, 1.5]
        .iter()
        .map(|k| (k * arm, k * arm))
        .collect();

    // Asymmetric G1 arms (Euler spiral / biarc projection across chord):
    let u = Point::new((vb.x - va.x) / chord, (vb.y - va.y) / chord);
    let cross_a = ta.x * u.y - ta.y * u.x;
    let cross_b = u.x * tb.y - u.y * tb.x;
    if (cross_a * cross_b > 0.0) && (cross_a.abs() + cross_b.abs() > 1e-4) {
        let sum = cross_a.abs() + cross_b.abs();
        let d0 = (chord * (2.0 / 3.0) * (cross_b.abs() / sum)).clamp(0.1 * chord, 1.5 * chord);
        let d1 = (chord * (2.0 / 3.0) * (cross_a.abs() / sum)).clamp(0.1 * chord, 1.5 * chord);
        arms.push((d0, d1));
        arms.push((d0 * 1.2, d1 * 1.2));
        arms.push((d0 * 0.8, d1 * 0.8));
    }

    // The cubics with the run's own area and first moment.
    let mut pts = vec![va];
    let mut i = a;
    loop {
        shape::flatten_segment(c.verts[i], &c.seg(i), &mut pts);
        if i == b {
            break;
        }
        i = (i + 1) % n;
    }
    let to_vec = |p: Point| inkvec_core::Vec2 { x: p.x, y: p.y };
    for (c1, c2) in inkvec_fit::multimodel::fit_cubic_moments(&pts, to_vec(ta), to_vec(tb)) {
        arms.push((c1.dist(va), c2.dist(vb)));
    }
    let mut out = Vec::new();
    for (d0, d1) in arms {
        if !(d0.is_finite() && d1.is_finite())
            || d0 <= 0.0
            || d1 <= 0.0
            || d0 > 2.0 * chord
            || d1 > 2.0 * chord
        {
            continue;
        }
        let c1 = Point::new(va.x + d0 * ta.x, va.y + d0 * ta.y);
        let c2 = Point::new(vb.x - d1 * tb.x, vb.y - d1 * tb.y);
        // The run's segments go; vertex a is joined to vertex b + 1 by the cubic.
        let mut verts = Vec::new();
        let mut segs = Vec::new();
        let mut covered = Vec::new();
        let mut j = next;
        loop {
            verts.push(c.verts[j]);
            segs.push(c.segs[j].clone());
            covered.push(c.covered[j]);
            if j == prev {
                break;
            }
            j = (j + 1) % n;
        }
        verts.push(va);
        segs.push(Segment::Cubic(c1, c2, vb));
        covered.push(false);
        out.push((
            CycRing {
                verts,
                segs,
                covered,
            },
            extra,
            "bridge",
        ));
    }
    out
}

/// Ring `c` with segment `k` dropped and the lines either side extended to their meeting
/// point, or `None` when either neighbour is not a line, the ring would fall below three
/// segments, or the lines do not meet ahead of the incoming one and behind the outgoing one.
fn cut_corner(c: &CycRing, k: usize) -> Option<CycRing> {
    let n = c.len();
    if n < 4 {
        return None;
    }
    let prev = (k + n - 1) % n;
    let next = (k + 1) % n;
    if !matches!(c.segs[prev], Segment::Line(_)) || !matches!(c.segs[next], Segment::Line(_)) {
        return None;
    }
    let (p0, p1) = (c.verts[prev], c.verts[k]);
    let (q0, q1) = (c.verts[next], c.verts[(next + 1) % n]);
    let (x, s, t) = intersect(p0, p1, q0, q1)?;
    if !(s > 1.0 && t < 0.0) {
        return None;
    }
    let mut out = c.clone();
    // Vertex k becomes the corner; vertex k + 1 and segment k go. The segment now leaving
    // vertex k is the old segment k + 1, a line re-targeted to its own end by `seg`.
    out.verts[k] = x;
    out.segs[k] = c.segs[next].clone();
    out.covered[k] = c.covered[next];
    out.verts.remove(next);
    out.segs.remove(next);
    out.covered.remove(next);
    Some(out)
}

/// The unit normal of the chord `p → q` pointing away from the face (`e_now`).
fn outward_normal(p: Point, q: Point, e_now: &Region) -> Option<Point> {
    let d = unit(Point::new(q.x - p.x, q.y - p.y))?;
    let nrm = Point::new(-d.y, d.x);
    let mid = Point::new(0.5 * (p.x + q.x), 0.5 * (p.y + q.y));
    let probe = Point::new(mid.x + 0.35 * nrm.x, mid.y + 0.35 * nrm.y);
    Some(if e_now.contains(probe) {
        Point::new(-nrm.x, -nrm.y)
    } else {
        nrm
    })
}

/// The unit direction a segment leaves vertex `i` in.
fn tangent_at_start(c: &CycRing, i: usize) -> Option<Point> {
    let a = c.verts[i];
    let s = c.seg(i);
    let q = match s {
        Segment::Line(p) => p,
        Segment::Cubic(c1, c2, p) => [c1, c2, p].into_iter().find(|q| q.dist(a) > 1e-9)?,
        Segment::Arc { .. } => point_on(a, &s, 0.01),
    };
    unit(Point::new(q.x - a.x, q.y - a.y))
}

/// The unit direction a segment arrives at its end in.
fn tangent_at_end(c: &CycRing, i: usize) -> Option<Point> {
    let a = c.verts[i];
    let s = c.seg(i);
    let e = s.end();
    let q = match s {
        Segment::Line(_) => a,
        Segment::Cubic(c1, c2, _) => [c2, c1, a].into_iter().find(|q| q.dist(e) > 1e-9)?,
        Segment::Arc { .. } => point_on(a, &s, 0.99),
    };
    unit(Point::new(e.x - q.x, e.y - q.y))
}

fn unit(v: Point) -> Option<Point> {
    let l = v.x.hypot(v.y);
    (l > 1e-12).then(|| Point::new(v.x / l, v.y / l))
}

/// The intersection of line `p0 → p1` with line `q0 → q1`: the point, and its parameters
/// `s` on the first (0 at `p0`, 1 at `p1`) and `t` on the second (0 at `q0`, 1 at `q1`).
fn intersect(p0: Point, p1: Point, q0: Point, q1: Point) -> Option<(Point, f64, f64)> {
    let (dx, dy) = (p1.x - p0.x, p1.y - p0.y);
    let (ex, ey) = (q1.x - q0.x, q1.y - q0.y);
    let den = dx * ey - dy * ex;
    let scale = (dx.hypot(dy) * ex.hypot(ey)).max(1e-12);
    if den.abs() < 1e-6 * scale {
        return None;
    }
    let (fx, fy) = (q0.x - p0.x, q0.y - p0.y);
    let s = (fx * ey - fy * ex) / den;
    let t = (fx * dy - fy * dx) / den;
    Some((Point::new(p0.x + s * dx, p0.y + s * dy), s, t))
}

#[cfg(test)]
mod tests;
