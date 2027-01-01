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
//!    ([`check::gate_count`]); of those, the cheapest in numbers and turning ([`score`]).
//!
//! A run nothing cheaper replaces is written as it would be without this stage ([`kept`]), so
//! it does not cost the face the others. A completed face is not underlapped: its edge
//! already lies under what covers it.
//!
//! What is painted over a face is a choice where faces lie side by side, and decides which
//! of the two is whole. So before the faces are completed for good, the paint order that
//! makes them cheapest is looked for ([`order`]).
//!
//! **Where it sits.** Inside [`crate::emit::emit_color`], after the first writing pass (which
//! says what is painted, and in which order to begin with) and before the seams: Quality
//! mode, unless `INKVEC_COMPLETION=0`.
//!
//! Not from the literature in this form; the closest are layered vectorisers that recover
//! occluded shapes by generative inpainting (LayerPeeler, AmodalSVG; `docs/DESIGN.md` §2.4),
//! which this is not: no pixel anyone can see is invented, by the theorem.

use inkvec_core::math::DetMath;
mod check;
mod kept;
pub(crate) mod order;
mod region;
mod runs;
mod shape;

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

use inkvec_core::Point;
use inkvec_fit::curves::Segment;
use inkvec_fit::primitives::{fit_ellipse_screened, taubin_ellipse, PrimitiveFit, PrimitiveKind};
use inkvec_fit::FittedPath;
use rayon::prelude::*;

use crate::faces::FaceRings;
use crate::pathdata::ring_to_segments;
use crate::seams::Overrides;
pub(crate) use check::gate_count;
use order::Around;
use region::{Region, Rule};
use runs::{
    bridges, cheapest_first, corner_cuts, mark_tried, next_run, offset_run, replacements, run_band,
    segment_covered, underlapped, CycRing,
};
pub(crate) use shape::{EndCap, JoinKind};

/// How far a completed edge first tries to reach under its cover, px: a pixel, so the
/// cover's anti-aliased pixels have the completed face under them and not the ground.
pub(crate) const REACH: f64 = 1.0;

/// The cover shrunk by this much, px, before it bounds a completion: none, the exact
/// interval (measured against 0.5 px in phase 2 of chain R: no gain at any condition).
const MARGIN: f64 = 0.0;

/// How far around a face the cover is read, px.
const PAD: f64 = 8.0;

/// Regions nearer than this meet, px: past the seam between what neighbours are written as.
const MEETS: f64 = 0.75;

/// How far around what one run's replacement changes it is judged, px: past the reach and
/// the junction taper of the lower bound.
const WINDOW: f64 = 3.0;

/// What a radian an outline turns is worth, in numbers: of two shapes with as many numbers
/// the one with fewer corners is nearer to what an artist draws. Between 0.01 and 3 the
/// drawings are the same but for a few icons.
const TURN: f64 = 1.0;

/// What a shape costs: the numbers it is written with, and how far it turns, radians.
fn score(numbers: f64, turning: f64) -> f64 {
    numbers + TURN * turning
}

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
    /// Per face, whether it is painted as a fill.
    pub(crate) painted: &'a [bool],
    /// Per face, whether it paints opaque everywhere it paints (it can cover).
    pub(crate) covers: &'a [bool],
    /// Per face, whether it may be completed (opaque, written from its own rings, nothing
    /// punched out of it).
    pub(crate) candidate: &'a [bool],
    /// The gate's count of the element a face is written as without a completion, with its
    /// edges moved as the underlap moves them.
    pub(crate) written: &'a (dyn Fn(usize, &Overrides) -> f64 + Sync),
    /// How the underlap moves a face's edges under the faces painted above it.
    pub(crate) lap: &'a (dyn Fn(usize, &[usize]) -> Overrides + Sync),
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
    /// What it costs, turning included ([`score`]).
    cost: f64,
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
/// half pixel that the underlap of [`crate::seams`] reaches at least, so a completed face, which the
/// underlap no longer moves, keeps the ground out of the cover's anti-aliased edge.
pub(crate) const UNDER: f64 = 0.5;

/// Over how many pixels from a junction the reach under the cover ramps up to [`UNDER`]:
/// where the face, its cover and a third paint meet, the reach tapers to nothing, as the
/// underlap's does over the same distance (`crate::seams`'s taper).
const TAPER: f64 = 12.0;

/// Steps of the ramp in [`required_region`].
const RAMP: u32 = 4;

/// The region a completion of a face that shows `v` must cover: what it shows, and the
/// cover `u` within [`UNDER`] of it, the reach ramping from nothing at a third paint to
/// [`UNDER`] at [`TAPER`] from it (in [`RAMP`] steps). The lower end of the interval,
/// raised from `V` so that no completion opens a seam where the face meets what is painted
/// over it, and no higher than the underlap it replaces.
pub(crate) fn required_region(v: &Region, u: &Region) -> Region {
    let round = v.dilate(UNDER);
    let third = round.minus(v).minus(u);
    let mut need = v.clone();
    for k in 1..=RAMP {
        let s = k as f64 / RAMP as f64;
        let reach = match k {
            RAMP => round.intersect(u),
            _ => v.dilate(UNDER * s).intersect(u),
        };
        let Some((x0, y0, x1, y1)) = reach.bbox() else {
            continue;
        };
        // What of the third paint is too far to come to the reach need not be grown.
        let far = TAPER * s + 1.0;
        let third = third.crop(x0 - far, y0 - far, x1 + far, y1 + far);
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

/// What a face is drawn as under some set of covers.
pub(crate) struct Drawn {
    /// Its cost ([`score`]).
    pub(crate) cost: f64,
    /// Whether something painted over it lies on what it draws.
    pub(crate) tried: bool,
    /// Its completion, when one is cheaper than what it is without.
    pub(crate) completion: Option<Completion>,
}

/// A face as the document has it, whatever is painted over it.
struct Face {
    /// What it is written as now.
    region: Region,
    /// That grown by [`MEETS`], and by each step of the reach into a seam ([`shown`]).
    round: Region,
    steps: Vec<Region>,
    /// What it holds in the map.
    map: Region,
    /// How far its outline turns, radians.
    turning: f64,
}

/// [`Drawn`] by the face and the faces above it.
type Seen = HashMap<(usize, Vec<usize>), Arc<Drawn>>;

/// The faces, and what each came to under the covers it was looked at with.
pub(crate) struct Stage<'a> {
    inp: &'a Input<'a>,
    /// Per painted face.
    faces: Vec<Option<Face>>,
    /// What the strokes paint, and what their faces hold in the map: over everything.
    strokes: (Region, Region),
    /// Every painted face's region in the map, to tell a seam only one face borders from one
    /// at a junction.
    all: Region,
    /// What a completion of each face can go under.
    pub(crate) around: Around,
    /// [`Stage::drawn`] by the face and what of its cover it can go under.
    seen: Mutex<Seen>,
}

impl<'a> Stage<'a> {
    /// Reads the faces.
    pub(crate) fn new(inp: &'a Input<'a>) -> Self {
        let n = inp.order.len();
        let faces: Vec<Option<Face>> = (0..n)
            .into_par_iter()
            .map(|f| {
                inp.painted[f].then(|| {
                    let region = face_region(inp, f);
                    let step = |k| region.dilate(UNDER * f64::from(k) / f64::from(RAMP));
                    Face {
                        round: region.dilate(MEETS),
                        steps: (1..=RAMP).map(step).collect(),
                        region,
                        map: map_region(inp, f),
                        turning: face_rings(inp, f).iter().map(|r| turning(r)).sum(),
                    }
                })
            })
            .collect();
        let stroked = |all: Region, &s: &usize| all.union(&map_region(inp, s));
        let strokes = (
            stroke_cover(inp.strokes),
            inp.stroke_faces.iter().fold(Region::empty(), stroked),
        );
        let maps = faces.iter().flatten();
        let all = maps.fold(Region::empty(), |all, f| all.union(&f.map));
        let boxes: Vec<_> = faces
            .iter()
            .map(|f| f.as_ref().and_then(|f| f.region.bbox()))
            .collect();
        let within = PAD + TAPER;
        let near: Vec<Vec<usize>> = (0..n)
            .map(|f| {
                let Some(a) = boxes[f] else {
                    return Vec::new();
                };
                let close = |g: &usize| {
                    boxes[*g].is_some_and(|b| {
                        a.0 - within < b.2
                            && b.0 < a.2 + within
                            && a.1 - within < b.3
                            && b.1 < a.3 + within
                    })
                };
                let others = (0..n).filter(|&g| g != f && inp.covers[g]);
                others.filter(close).collect()
            })
            .collect();
        let meets = (0..n)
            .map(|f| {
                let Some(face) = &faces[f] else {
                    return Vec::new();
                };
                let on = |r: &Region| !face.round.intersect(r).is_empty();
                let meets = |&&g: &&usize| faces[g].as_ref().is_some_and(|g| on(&g.region));
                let faces = near[f].iter().filter(meets).copied();
                faces.chain(on(&strokes.0).then_some(n)).collect()
            })
            .collect();
        Self {
            inp,
            faces,
            strokes,
            all,
            around: Around { near, meets },
            seen: Mutex::default(),
        }
    }

    /// Whether a corner of the picture is in face `f`: then it is ground, and not a shape on
    /// it.
    pub(crate) fn holds_a_corner(&self, f: usize) -> bool {
        let (Some(face), Some((x0, y0, x1, y1))) = (&self.faces[f], self.inp.canvas) else {
            return false;
        };
        let (l, t, r, b) = (x0 + 0.5, y0 + 0.5, x1 - 0.5, y1 - 0.5);
        let corners = [(l, t), (r, t), (r, b), (l, b)];
        corners
            .iter()
            .any(|&(x, y)| face.region.contains(Point::new(x, y)))
    }

    /// What face `f` is drawn as under `above`, as [`Around::above`] gives it.
    pub(crate) fn drawn(&self, f: usize, above: &[usize]) -> Arc<Drawn> {
        let key = (f, above.to_vec());
        let seen = || self.seen.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(known) = seen().get(&key) {
            return known.clone();
        }
        let new = Arc::new(self.draw(f, &key.1));
        seen().insert(key, new.clone());
        new
    }

    fn draw(&self, f: usize, above: &[usize]) -> Drawn {
        let lap = (self.inp.lap)(f, above);
        let Some(face) = &self.faces[f] else {
            return Drawn {
                cost: 0.0,
                tried: false,
                completion: None,
            };
        };
        let now = (self.inp.written)(f, &lap);
        let tried = self.inp.candidate[f].then(|| self.complete(f, face, above, &lap, now));
        let completion = tried.flatten();
        Drawn {
            cost: match completion.as_ref().and_then(Option::as_ref) {
                Some(c) => c.cost,
                None => score(now, face.turning),
            },
            tried: completion.is_some(),
            completion: completion.flatten(),
        }
    }

    /// The cheapest certified completion of face `f`, which costs `now` numbers with the edges
    /// `lap` moves, under `above` and the strokes. `None` when nothing painted over it lies
    /// on what it draws.
    fn complete(
        &self,
        f: usize,
        face: &Face,
        above: &[usize],
        lap: &Overrides,
        now: f64,
    ) -> Option<Option<Completion>> {
        let e_now = &face.region;
        let (x0, y0, x1, y1) = e_now.bbox()?;
        let over = |strokes: &Region, of: fn(&Face) -> &Region, pad: f64| {
            let crop = |r: &Region| r.crop(x0 - pad, y0 - pad, x1 + pad, y1 + pad);
            let faces = above.iter().filter_map(|&g| self.faces[g].as_ref());
            faces.fold(crop(strokes), |all, g| all.union(&crop(of(g))))
        };
        let u = over(&self.strokes.0, |g| &g.region, PAD);
        if u.is_empty() || face.round.intersect(&u).area() < 0.5 {
            return None;
        }
        // What the faces above cover in the map, as against what they paint: where the two
        // differ next to a face, its underlap painted the gap, and so must its completion.
        let map_above = over(&self.strokes.1, |g| &g.map, PAD + TAPER);
        let crop = (x0 - PAD, y0 - PAD, x1 + PAD, y1 + PAD);
        let v = shown(f, face, &u, &map_above, &self.all, crop);
        if v.area() < 1.0 {
            return None;
        }
        let edges = kept::edges(self.inp, f, lap);
        Some(complete_face(self.inp, f, face, (&u, &v), &edges, now))
    }
}

/// The completions under the paint ranks given, and the faces that were tried: those with
/// something painted over them that were candidates. A tried face missing from the
/// completions was refused (no candidate was cheaper and certified).
pub(crate) fn complete_report(
    stage: &Stage,
    ranks: &[Option<usize>],
) -> (HashMap<usize, Completion>, Vec<usize>) {
    let mut done = HashMap::new();
    let mut tried = Vec::new();
    let faces: Vec<usize> = (0..ranks.len())
        .filter(|&f| stage.inp.candidate[f] && stage.inp.painted[f])
        .collect();
    let of = |&f: &usize| (f, stage.drawn(f, &stage.around.above(f, ranks)));
    let drawn: Vec<_> = faces.par_iter().map(of).collect();
    for (f, drawn) in drawn {
        if drawn.tried {
            tried.push(f);
        }
        if let Some(c) = &drawn.completion {
            done.insert(f, c.clone());
        }
    }
    (done, tried)
}

/// How far a closed polygon turns, radians. For a flattened outline that is how far the
/// outline does, its corners included.
fn turning(polygon: &[Point]) -> f64 {
    let mut q: Vec<Point> = Vec::with_capacity(polygon.len());
    for &p in polygon {
        if q.last().is_none_or(|l| l.dist(p) > SAME_POINT) {
            q.push(p);
        }
    }
    while q.len() > 1 && q[0].dist(q[q.len() - 1]) <= SAME_POINT {
        q.pop();
    }
    let n = q.len();
    let turn = |i: usize| {
        let (u, v) = (q[(i + 1) % n] - q[i], q[(i + 2) % n] - q[(i + 1) % n]);
        u.cross(v).det_atan2(u.dot(v)).abs()
    };
    (0..n).filter(|_| n > 2).map(turn).sum()
}

/// Points of a polygon closer than this are one, px: a step that short has no direction.
const SAME_POINT: f64 = 1e-3;

/// The cheapest certified completion of face `f`, written now as `face` with `edges`, under
/// its cover `u`, where it shows `v`; `before` is what it costs now, in numbers.
fn complete_face(
    inp: &Input,
    f: usize,
    face: &Face,
    (u, v): (&Region, &Region),
    edges: &[kept::Edge],
    before: f64,
) -> Option<Completion> {
    let e_now = &face.region;
    let h = allowed_region(e_now, v, u, MARGIN);
    let l = required_region(v, u);
    let hb = h.bbox()?;
    let mut best: Option<Completion> = None;
    // A face written as a primitive gets no underlap, so a tie buys it nothing.
    let prim_now = is_primitive_face(inp, f);
    // Never the whole canvas: a face completed to the frame becomes the page, and which face
    // is the page (and whether the artist drew one at all) is the emitter's decision, not a
    // completion's. On an opaque intake a logo touching the frame was otherwise completed to
    // a black canvas with the white page painted over it in pieces.
    let canvas = inp.canvas;
    let fills_canvas = |region: &Region| -> bool {
        match (canvas, region.bbox()) {
            (Some(c), Some(r)) => {
                let near = CANVAS_NEAR * (c.2 - c.0).max(c.3 - c.1);
                r.0 <= c.0 + near && r.1 <= c.1 + near && r.2 >= c.2 - near && r.3 >= c.3 - near
            }
            _ => false,
        }
    };
    let mut consider =
        |shape: Shape, kind: &str, (after, turn): (f64, f64), of: (&Region, &Region)| {
            let (region, need) = of;
            let cost = score(after, turn);
            // Never more than the face costs now. A tie is kept: the completed face reaches under
            // its cover all along.
            if cost > score(before, face.turning) + ROUNDING
                || (prim_now && after >= before)
                || best.as_ref().is_some_and(|b| b.cost <= cost)
                || fills_canvas(region)
            {
                return;
            }
            // The solver proposes only what its own measure passes; the checker decides.
            let m = check::measure(need, region, &h);
            let certified = m.holds() && check::certify_completion(need, region, &h);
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
                    cost,
                    kind: kind.to_string(),
                });
            }
        };

    // Primitives through the boundary the face owns; none has a corner a circle has not.
    let round = std::f64::consts::TAU;
    for (kind, name, numbers, reg) in round_shapes(&owned_points(inp, f, u), hb) {
        consider(Shape::Prim(kind), name, (numbers, round), (&reg, &l));
    }
    for (kind, reg) in rects(&face_rings(inp, f), &l, v, hb) {
        consider(Shape::Prim(kind), "rect", (6.0, round), (&reg, &l));
    }
    // The face's own rings with the covered runs replaced.
    let redrawn = simplified_rings(inp, f, e_now, u, &l, &h, hb, edges);
    if let Some(r) = &redrawn {
        let costs = (gate_count(&r.d), r.turning);
        consider(
            Shape::Path(r.d.clone()),
            &r.kinds,
            costs,
            (&r.region, &r.need.union(v)),
        );
    }
    if inkvec_core::env::number("INKVEC_COMPLETION_DUMP").is_some_and(|x| x as usize == f) {
        dump(
            f,
            &[
                (u, [90, 90, 200]),
                (v, [200, 200, 90]),
                (&l.minus(v), [90, 200, 90]),
            ],
            redrawn.as_ref().map(|r| &r.region),
            (hb.0 - 1.0, hb.1 - 1.0, hb.2 + 1.0, hb.3 + 1.0),
        );
    }
    best
}

/// What two sums of the same costs can differ by.
const ROUNDING: f64 = 1e-9;

/// What face `f` shows, written now as `face` under its cover `u`: its own region outside
/// the cover, and the seam between its region and a cover drawn narrower than the face
/// above's region in the map, where the face's underlap paints it today. As the underlap
/// does, the reach into the seam tapers off towards any other face over [`TAPER`]: at a
/// junction of three paints, nothing.
fn shown(
    f: usize,
    face: &Face,
    u: &Region,
    map_above: &Region,
    all_faces: &Region,
    crop: (f64, f64, f64, f64),
) -> Region {
    let e_now = &face.region;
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
        for (k, step) in (1..=RAMP).zip(&face.steps) {
            let reach = step.intersect(&seam);
            if !reach.is_empty() {
                let taper = TAPER * f64::from(k) / f64::from(RAMP);
                gap = gap.union(&reach.minus(&others.dilate(taper)));
            }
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

/// An ellipse further than this from the boundary a face owns, px root mean square, is not
/// fitted: it would leave the face's interval all along it.
const ELLIPSE_OFF: f64 = 1.0;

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
    let sigma = vec![1.0; owned.len()];
    let mut add = |kind: PrimitiveKind, name: &'static str, cost: f64| {
        if let Some(reg) = bounded_region(&[shape::flatten_primitive(&kind)], hb) {
            out.push((kind, name, cost, reg));
        }
    };
    let circle = inkvec_fit::primitives::fit_circle(owned, &sigma);
    if let Some(c) = &circle {
        for e in [REACH, 0.5, 0.0] {
            add(PrimitiveKind::Circle { c: c.c, r: c.r + e }, "circle", 3.0);
        }
    }
    let most = owned.len() as f64 * ELLIPSE_OFF * ELLIPSE_OFF;
    // Where the conic through the points is no ellipse, neither is the outline.
    let oval = taubin_ellipse(owned, &sigma);
    if let Some(el) = oval.and_then(|_| fit_ellipse_screened(owned, &sigma, circle, most)) {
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
            for &e in grow {
                let kind = PrimitiveKind::RoundRect {
                    x: vx0 - e,
                    y: vy0 - e,
                    w: vx1 - vx0 + 2.0 * e,
                    h: vy1 - vy0 + 2.0 * e,
                    rx: 0.0,
                };
                if let Some(reg) = bounded_region(&[shape::flatten_primitive(&kind)], hb) {
                    out.push((kind, reg));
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

/// The face's outline rings with each run of covered segments replaced by a cheaper piece
/// that keeps the face within its interval: the corner its owned neighbours meet at, else a
/// chord a margin under the cover, else a chord at the run's ends, whichever is cheapest and
/// keeps the face in its interval there. A run that has none is left as `edges` has it
/// ([`kept`]). `None` when no ring changed, or when a ring is a primitive.
#[allow(clippy::too_many_arguments)]
fn simplified_rings(
    inp: &Input,
    f: usize,
    e_now: &Region,
    u: &Region,
    v: &Region,
    h: &Region,
    hb: (f64, f64, f64, f64),
    edges: &[kept::Edge],
) -> Option<Redrawn> {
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
    let mut kinds: Vec<&'static str> = Vec::new();
    let mut current = region_of(&cyc)?;
    for r in 0..cyc.len() {
        while let Some((a, b)) = next_run(&cyc[r]) {
            // Whatever happens, this run has been tried; the options inherit that, so one
            // that keeps some of the run's segments does not hand them back untried.
            mark_tried(&mut cyc[r], a, b);
            let mut options = corner_cuts(&cyc[r], a, b);
            options.extend(replacements(&cyc[r], a, b, e_now));
            options.extend(bridges(&cyc[r], a, b));
            options.extend(offset_run(&cyc[r], a, b, e_now).map(|o| (o, "offset")));
            let options = cheapest_first(options, &cyc[r], underlapped(&cyc[r], r, a, b, edges));
            // The lower bound along this run: the band round its own geometry. The face's
            // other runs keep their own reach to meet, in their own turn.
            let band = run_band(&cyc[r], a, b);
            let need = v.intersect(&band);
            for (opt, what) in options {
                let mut trial = cyc.clone();
                trial[r] = opt;
                let Some(reg) = region_of(&trial) else {
                    continue;
                };
                let Some((wx0, wy0, wx1, wy1)) =
                    reg.minus(&current).union(&current.minus(&reg)).bbox()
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
                    cyc = trial;
                    current = reg;
                    changed = true;
                    if !kinds.contains(&what) {
                        kinds.push(what);
                    }
                    break;
                }
            }
        }
    }
    if !changed {
        return None;
    }
    let turning = cyc.iter().map(|c| turning(&c.polygon())).sum();
    let need = kept::keep(edges, &mut cyc, v);
    let mut d = String::new();
    for c in &cyc {
        c.d(inp.decimals, &mut d);
    }
    Some(Redrawn {
        d,
        region: region_of(&cyc)?,
        need,
        turning,
        kinds: kinds.join("+"),
    })
}

/// A face's own rings, redrawn.
struct Redrawn {
    /// Its path data.
    d: String,
    region: Region,
    /// What it has to cover, beside what the face shows.
    need: Region,
    /// How far its outline turns, radians.
    turning: f64,
    /// The replacements its runs took.
    kinds: String,
}

#[cfg(test)]
mod tests;
