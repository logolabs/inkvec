//! What the picture says of every edge, pixel by pixel: an area, and how far off it may be.
//!
//! The solve leaves a polygon whose areas are the picture's, nearly. Three things are left over.
//! It moves a boundary by what that changes in the pixels it runs through, so where one only
//! clips the corner of a pixel, or its tip ends just short of one, nothing moves it any more. A
//! symmetry then puts the mean of two halves in the place of both. And where several edges run
//! through one pixel, the picture holds one colour for all of them, and the solve settles on one
//! of many ways to share it out.
//!
//! So the picture is read once more against the final polygons. In a pixel with the edges `i`,
//! across which the colour steps by `sᵢ`, whose polygons are off by areas `aᵢ` of variance `fᵢ`
//! ([`AREA`] squared, and more where the noise of a JPEG has moved the solve), the colour is off by
//! `Σ aᵢ·sᵢ` and by a noise of covariance `N`. What that says of the areas is
//!
//! `aᵢ = fᵢ·sᵢ·M⁻¹·off`, to within `fᵢ·(1 − fᵢ·sᵢ·M⁻¹·sᵢ)`, with `M = Σ fᵢ·sᵢ·sᵢᵀ + N`.
//!
//! Where one edge steps from black to white that is the area to a thousandth of a pixel. Where two
//! sides of a hairline share the pixel it is what they have together, and next to nothing of
//! either; where the step is four levels, it is what the noise of a level allows. And in a JPEG,
//! whose colours are off more than its brightness ([`CodecNoise`]), it is what its brightness says
//! where there is a step in that.

use super::doubt::ends;
use super::{Problem, Vars};
use crate::codec_noise::{along as noise_along, CodecNoise, OUTLINE};
use crate::gradient::FillModel;
use inkvec_core::Point;

/// What the picture says of an edge in one pixel.
#[derive(Clone, Copy, Debug)]
pub struct Reading {
    /// Where it is read: a side of the edge's polygon, and how far along it, from 0 to 1.
    pub side: (usize, f64),
    /// The pixel. The polygon may pass by it: then it is the last of a corner's tip.
    pub pixel: (i64, i64),
    /// The area that the edge cuts off there beyond its polygon, px²: positive if it goes round it
    /// counterclockwise with `y` pointing up.
    pub area: f64,
    /// How far off the area is that the two have together, px².
    pub doubt: f64,
}

/// How far off the area of a polygon may be in a pixel that says nothing of it, px²; the solve
/// may be off by more where the colours themselves are.
const AREA: f64 = 0.1;

/// And how far at most.
const FAR: f64 = 0.5;

/// The standard deviation of a colour written with 256 levels, from 0 to 1.
const LEVEL: f64 = 0.001_13;

/// How much of the points' scatter about a smooth curve ([`super::doubt::jitter`]) is in the
/// pixels: the solve makes it larger, for a zigzag costs it next to nothing.
const SCATTER: f64 = 0.8;

/// The least a pixel's area is doubted in a picture of up to 128 px, px².
const LEAST: f64 = 0.004_8;

/// What the median of a mean of three squares is of their variance.
const MEDIAN: f64 = 0.79;

/// How many sides of a polygon apart two of its passages through one pixel are the two sides of a
/// tip, whose area is one.
const TIP: usize = 4;

/// The share of a pixel in which a tip shows, from the least to the most: with more of the other
/// face in it a pixel is its own.
const SHOWS: (f64, f64) = (0.01, 0.5);

/// How many times its doubt the area of a tip has to be: the edge is not known to be there.
const SURE: f64 = 3.0;

/// How much of what is unexplained in the pixel a tip may leave so, as a share.
const REST: f64 = 0.5;

/// An edge in a pixel: where it is longest, and the change of colour across it.
#[derive(Clone, Copy)]
struct Passage {
    edge: usize,
    side: usize,
    len: f64,
    mid: Point,
    step: [f64; 4],
    /// How far off its polygon's area may be, squared.
    free: f64,
    /// And what [`seam`] adds to its doubt, squared.
    seam: f64,
}

/// Finds which side of an edge's polygon runs between two unknowns.
struct Sides<'a> {
    vars: &'a Vars,
    /// Which of its edge's points each unknown is, but for junctions.
    index: Vec<u32>,
}

impl<'a> Sides<'a> {
    fn new(vars: &'a Vars, unknowns: usize) -> Self {
        let mut index = vec![u32::MAX; unknowns];
        for ids in &vars.var {
            for (i, &v) in ids.iter().enumerate() {
                if !vars.junction[v as usize] {
                    index[v as usize] = i as u32;
                }
            }
        }
        Self { vars, index }
    }

    fn of(&self, edge: usize, (a, b): (u32, u32)) -> Option<usize> {
        let ids = &self.vars.var[edge];
        let n = ids.len();
        let is = |i: usize| ids[i] == a && ids[(i + 1) % n] == b;
        let known = [(self.index[a as usize], 0), (self.index[b as usize], n - 1)];
        match known.into_iter().find(|k| k.0 != u32::MAX) {
            Some((i, back)) => Some((i as usize + back) % n).filter(|&i| is(i)),
            None => (0..n).find(|&i| is(i)),
        }
    }
}

/// Every edge's readings (after [`Problem::bucket_band`] at `pos`). `scatter` is the colour that
/// the scatter of the points stands for, squared.
pub(super) fn read(
    prob: &Problem,
    band: &super::band::Band,
    vars: &Vars,
    pos: &[Point],
    scatter: f64,
    codec: Option<&CodecNoise>,
) -> Vec<Vec<Reading>> {
    let mut out = vec![Vec::new(); vars.var.len()];
    let sides = Sides::new(vars, pos.len());
    let least = LEAST * (prob.w.min(prob.h) as f64 / 128.0).max(1.0);
    let (noise, near) = noise(prob, band, scatter);
    let of = |f: u16| {
        noise
            .get(f as usize)
            .copied()
            .unwrap_or(noise[noise.len() - 1])
    };

    let shaded = |f: u16| {
        let fill = prob.face.get(f as usize);
        fill.is_some_and(|m| !matches!(m, FillModel::Flat(_)))
    };
    let mut here: Vec<Passage> = Vec::new();
    prob.visit_cut(band, |res, pieces| {
        here.clear();
        let mut e2 = 0.0f64;
        let mut noise = [[0.0; 4]; 4];
        for (pc, step) in pieces {
            if here.is_empty() {
                let at = |a: f64, b: f64| (0.5 * (a + b)).round() as i64;
                let pixel = (at(pc.from.x, pc.to.x), at(pc.from.y, pc.to.y));
                e2 = e2.max(near.at(pixel.0, pixel.1));
                if let Some(c) = codec {
                    noise = c.at(prob.w, pixel, OUTLINE);
                }
            }
            e2 = e2.max(of(pc.l)).max(of(pc.r));
            let edge = pc.edge as usize;
            let Some(side) = sides.of(edge, ends(pc)) else {
                continue;
            };
            here.push(Passage {
                edge,
                side,
                len: pc.from.dist(pc.to),
                mid: Point::new(0.5 * (pc.from.x + pc.to.x), 0.5 * (pc.from.y + pc.to.y)),
                step,
                free: 0.0,
                seam: if shaded(pc.l) && shaded(pc.r) {
                    seam(&step)
                } else {
                    0.0
                },
            });
        }
        one_each(&mut here, vars);
        for (i, row) in noise.iter_mut().enumerate() {
            row[i] += e2;
        }
        for p in &mut here {
            // Where the solve weighs all channels alike, this is what the noise moves it by.
            let square = p.step.iter().map(|d| d * d).sum::<f64>().max(1e-9);
            let by = codec.map_or(0.0, |_| noise_along(&noise, &p.step) / (square * square));
            p.free = AREA * AREA + by.min(FAR * FAR) + p.seam;
        }
        let Some(m) = inverse(&here, &noise) else {
            return;
        };
        for p in &here {
            let by = times(&m, p.step).map(|v| p.free * v);
            let dot = |v: [f64; 4]| by.iter().zip(v).map(|(a, b)| a * b).sum::<f64>();
            let open = p.free * (1.0 - dot(p.step)).max(0.0) + p.seam;
            out[p.edge].push(Reading {
                side: (p.side, along(vars, pos, p.edge, p.side, p.mid)),
                pixel: (p.mid.x.round() as i64, p.mid.y.round() as i64),
                area: dot(res),
                doubt: (least * least + open).sqrt(),
            });
        }
    });
    prob.visit_clear(band, |pixel, face, off, colour| {
        let mut noise = of(face).max(near.most(pixel.0, pixel.1));
        if let Some(c) = codec {
            let square = off.iter().map(|d| d * d).sum::<f64>().max(1e-12);
            let c = c.at(prob.w, (pixel.0 as i64, pixel.1 as i64), OUTLINE);
            noise += noise_along(&c, &off) / square;
        }
        let found = tip(prob, pixel, face, off, colour, noise);
        if let Some((edge, over, at, area, doubt)) = found {
            if let Some(side) = sides.of(edge, over) {
                out[edge].push(Reading {
                    side: (side, along(vars, pos, edge, side, at)),
                    pixel: (pixel.0 as i64, pixel.1 as i64),
                    area,
                    doubt: (least * least + doubt * doubt).sqrt(),
                });
            }
        }
    });
    out
}

/// How far along a side of an edge's polygon a point on it is, from 0 to 1.
fn along(vars: &Vars, pos: &[Point], edge: usize, side: usize, at: Point) -> f64 {
    let ids = &vars.var[edge];
    let (p, q) = (
        pos[ids[side] as usize],
        pos[ids[(side + 1) % ids.len()] as usize],
    );
    let (long, on) = (q - p, at - p);
    (on.dot(long) / long.dot(long).max(1e-12)).clamp(0.0, 1.0)
}

/// What the pixels that no edge crosses are off by, around every pixel.
struct Near {
    w: i64,
    h: i64,
    /// The mean square of a channel, and nothing where an edge runs or nobody looked.
    clear: Vec<f32>,
}

/// How far around a pixel that an edge crosses its noise is taken from, px.
const AROUND: i64 = 2;

/// And around a pixel that none crosses: far enough for most of those to have nothing of the
/// corner whose tip may be in it.
const WIDE: i64 = 4;

impl Near {
    /// The mean squares of the clear pixels around one, but for its own.
    fn around(&self, x: i64, y: i64, far: i64) -> impl Iterator<Item = f64> + '_ {
        ((y - far).max(0)..=(y + far).min(self.h - 1))
            .flat_map(move |cy| {
                ((x - far).max(0)..=(x + far).min(self.w - 1)).map(move |cx| (cx, cy))
            })
            .filter(move |&at| at != (x, y))
            .map(|(cx, cy)| f64::from(self.clear[(cy * self.w + cx) as usize]))
            .filter(|&v| v >= 0.0)
    }

    /// The variance of a channel's colour in a pixel that an edge crosses, as its clear neighbours
    /// tell.
    fn at(&self, x: i64, y: i64) -> f64 {
        let (sum, count) = (self.around(x, y, AROUND)).fold((0.0, 0), |(s, n), v| (s + v, n + 1));
        sum / f64::from(count.max(1))
    }

    /// The variance of a channel's colour in a pixel that no edge crosses, as most of its clear
    /// neighbours have it: the tip of a corner may be in one of them too.
    fn most(&self, x: usize, y: usize) -> f64 {
        let mut all: Vec<f64> = self.around(x as i64, y as i64, WIDE).collect();
        if all.is_empty() {
            return 0.0;
        }
        let half = all.len() / 2;
        *all.select_nth_unstable_by(half, f64::total_cmp).1 / MEDIAN
    }
}

/// The variance of a channel's colour in each face, and last in a face nothing is known of: the
/// rounding, the scatter of the outlines, and what the pixels of the face that no edge crosses are
/// off by. And what those are off by around every pixel.
fn noise(prob: &Problem, band: &super::band::Band, scatter: f64) -> (Vec<f64>, Near) {
    let always = LEVEL * LEVEL + SCATTER * SCATTER * scatter / 3.0;
    let mut near = Near {
        w: prob.w as i64,
        h: prob.h as i64,
        clear: vec![-1.0; prob.w * prob.h],
    };
    let mut off_by: Vec<Vec<f64>> = Vec::new();
    prob.visit_clear(band, |(x, y), face, off, _| {
        if off_by.len() <= face as usize {
            off_by.resize(face as usize + 1, Vec::new());
        }
        let square = off.iter().map(|d| d * d).sum::<f64>() / 3.0;
        off_by[face as usize].push(square);
        near.clear[y * prob.w + x] = square as f32;
    });
    let mut out: Vec<f64> = off_by
        .into_iter()
        .map(|mut v| {
            if v.is_empty() {
                return always;
            }
            let half = v.len() / 2;
            always + *v.select_nth_unstable_by(half, f64::total_cmp).1 / MEDIAN
        })
        .collect();
    out.push(always);
    (out, near)
}

/// The step between two shadings, in each of red, green and blue, that says where they meet to a
/// pixel.
const SEAM: f64 = 8.0 / 255.0;

/// How far off the area beside the seam of two shadings may be, squared, px⁴.
///
/// Where one shading of the artist's was cut into two gradients, they meet where their colours
/// nearly do, and any line there would do as well. The picture says next to nothing of which it
/// was; the label map's staircase did, and was drawn. The doubt is one pixel for a step of
/// [`SEAM`] and falls with its square, to nothing where two shadings truly meet in an edge.
fn seam(step: &[f64; 4]) -> f64 {
    let square = step.iter().map(|d| d * d).sum::<f64>();
    let off = 3.0 * SEAM * SEAM / square.max(3.0 * SEAM * SEAM);
    off * off
}

/// Make one passage of the pieces of an edge in a pixel that follow one another, and of the two
/// sides of a tip.
fn one_each(here: &mut Vec<Passage>, vars: &Vars) {
    if here.len() < 2 {
        return;
    }
    here.sort_by_key(|p| (p.edge, p.side));
    let mut out: Vec<(Passage, usize, usize)> = Vec::with_capacity(here.len());
    for p in here.iter() {
        match out.last_mut() {
            Some((q, _, to)) if q.edge == p.edge && p.side - *to <= TIP => {
                *to = p.side;
                if p.len > q.len {
                    *q = *p;
                }
            }
            _ => out.push((*p, p.side, p.side)),
        }
    }
    // Round the end of the ring.
    let mut i = 0;
    while i < out.len() {
        let edge = out[i].0.edge;
        let last = i + out[i..].iter().take_while(|o| o.0.edge == edge).count() - 1;
        let n = vars.var[edge].len();
        if last > i && out[i].1 + n - out[last].2 <= TIP {
            let q = out.remove(last).0;
            if q.len > out[i].0.len {
                out[i].0 = q;
            }
            i = last;
        } else {
            i = last + 1;
        }
    }
    here.clear();
    here.extend(out.into_iter().map(|o| o.0));
}

/// `(Σ free·s·sᵀ + noise)⁻¹` over the steps in a pixel.
fn inverse(here: &[Passage], noise: &[[f64; 4]; 4]) -> Option<[[f64; 4]; 4]> {
    let mut a = [[0.0; 8]; 4];
    for (r, row) in a.iter_mut().enumerate() {
        for (c, v) in row.iter_mut().take(4).enumerate() {
            let steps = here.iter().map(|h| h.free * h.step[r] * h.step[c]);
            *v = noise[r][c] + steps.sum::<f64>();
        }
        row[4 + r] = 1.0;
    }
    for p in 0..4 {
        let d = a[p][p];
        if d <= 0.0 {
            return None;
        }
        for v in &mut a[p] {
            *v /= d;
        }
        let pivot = a[p];
        for (r, row) in a.iter_mut().enumerate() {
            if r != p {
                let f = row[p];
                for (v, q) in row.iter_mut().zip(pivot) {
                    *v -= f * q;
                }
            }
        }
    }
    Some(a.map(|row| [row[4], row[5], row[6], row[7]]))
}

fn times(m: &[[f64; 4]; 4], v: [f64; 4]) -> [f64; 4] {
    m.map(|row| row.iter().zip(v).map(|(a, b)| a * b).sum())
}

/// The edge whose tip is in a pixel that no polygon crosses: the edge, the points its nearest side
/// runs between, where on it, the area, and its doubt.
type Found = (usize, (u32, u32), Point, f64, f64);

/// Which edge near a pixel explains what is in it besides its face, if one does.
fn tip(
    prob: &Problem,
    (x, y): (usize, usize),
    face: u16,
    off: [f64; 4],
    colour: &dyn Fn(u16) -> Option<[f64; 4]>,
    noise: f64,
) -> Option<Found> {
    let whole: f64 = off.iter().map(|d| d * d).sum();
    if whole < SURE * SURE * noise {
        return None;
    }
    let here = colour(face)?;
    let centre = Point::new(x as f64, y as f64);
    let mut best: Option<(f64, Found)> = None;
    for (cx, cy) in around(x, y, prob.w, prob.h) {
        let mut id = prob.head[cy * prob.w + cx];
        while let Some(pc) = usize::try_from(id).ok().and_then(|i| prob.pieces.get(i)) {
            id = pc.next;
            let other = match (pc.l == face, pc.r == face) {
                (true, false) => pc.r,
                (false, true) => pc.l,
                _ => continue,
            };
            let Some(there) = colour(other) else { continue };
            let step: [f64; 4] = std::array::from_fn(|c| there[c] - here[c]);
            let square: f64 = step.iter().map(|d| d * d).sum();
            let area = off.iter().zip(&step).map(|(o, d)| o * d).sum::<f64>() / square.max(1e-9);
            let doubt = (noise / square.max(1e-9)).sqrt();
            let rest = whole - area * area * square;
            if !(SHOWS.0.max(SURE * doubt)..SHOWS.1).contains(&area) || rest > REST * whole {
                continue;
            }
            // Where the piece comes closest to the middle of the pixel, and how far from the
            // pixel that is.
            let (a, b) = (pc.from, pc.to);
            let d = b - a;
            let u = ((centre - a).dot(d) / d.dot(d).max(1e-12)).clamp(0.0, 1.0);
            let at = Point::new(a.x + u * d.x, a.y + u * d.y);
            let out = |p: f64, c: f64| ((p - c).abs() - 0.5).max(0.0);
            let far = out(at.x, centre.x).powi(2) + out(at.y, centre.y).powi(2);
            if best.as_ref().is_some_and(|b| b.0 <= far) {
                continue;
            }
            // The edge is off towards the face that the pixel is in. (Not towards the side of
            // this piece that the pixel lies on: past the end of a tip that can be either.)
            let area = if pc.r == face { -area } else { area };
            best = Some((far, (pc.edge as usize, ends(pc), at, area, doubt)));
        }
    }
    best.map(|b| b.1)
}

/// The pixels around one, those that touch its sides first.
fn around(x: usize, y: usize, w: usize, h: usize) -> impl Iterator<Item = (usize, usize)> {
    const TO: [(i64, i64); 8] = [
        (0, -1),
        (-1, 0),
        (1, 0),
        (0, 1),
        (-1, -1),
        (1, -1),
        (-1, 1),
        (1, 1),
    ];
    TO.into_iter().filter_map(move |(dx, dy)| {
        let (cx, cy) = (x as i64 + dx, y as i64 + dy);
        let inside = cx >= 0 && cy >= 0 && cx < w as i64 && cy < h as i64;
        inside.then_some((cx as usize, cy as usize))
    })
}

#[cfg(test)]
mod tests;
