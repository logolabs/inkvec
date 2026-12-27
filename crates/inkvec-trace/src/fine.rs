//! Shapes finer than a pixel.
//!
//! The label map gives every pixel one colour. A gap between two fingers that is half a pixel
//! wide is then gone before the first outline is drawn, however well the outlines are placed
//! afterwards, and no later stage asks for it back: the drawing fits its pixels and still
//! shows a mitten. But the pixels say that the gap is there. Each of them is a mixture, so much
//! skin and so much page, and a row of such mixtures is a thin line.
//!
//! So every pixel is read as a mixture of inks ([`shares`]), the mixture is laid out inside
//! the pixel by what the pixels around it hold ([`place`]), and the outlines are taken from the
//! map of sub-squares this gives, four to a side. They need not be exact: the boundary solve
//! and the refit place them against the pixels as they always did. What they now have is the
//! right shapes.
//!
//! This is an enlargement that cannot make anything up, for each pixel keeps exactly the
//! amount of every ink it holds. That stays so when a network says where in a pixel an ink
//! lies ([`crate::Subpixel`], the command line's `--subpixel-net`): it only ranks the
//! sub-squares. It is worth it on very small pictures; at 128 px [`place`] is as good.
//!
//! # When
//!
//! Only where the pixels are what a renderer makes, the average of what each covers
//! ([`crate::ColorOptions::exact_pixels`]): an edge that a resize filter has widened reads as
//! a thin shape along every outline. And only if some pixel holds a visible share of an ink
//! that the labels have nowhere around it. Then nothing the labels tell is wrong or missing,
//! and the map is the one it always was.
//!
//! On about one small picture in six it cannot be told what the pixels are ([`Exact::Perhaps`]).
//! There it is worth it all the same: read any other way, a dense one falls apart into its mixed
//! colours. Of 186 icons made smaller to 48 px by a bicubic filter it was 43, and their typical
//! error against the artist's file, enlarged, fell by 26 % (22 closer, 2 further).

mod place;
mod shares;
#[cfg(test)]
mod tests;

use crate::color::{rgb_to_oklab, Palette};
use crate::front_end::Faces;
use crate::gradient::{self, FillFit, FillModel};
use crate::planar::{self, PlanarMap};
use crate::symmetry::{self, Mirror, Symmetry};
use crate::Exact;
use inkvec_core::Point;
use place::{Inside, CELLS, U};
use shares::{Ink, Opacity, Reading};

/// The largest picture read, in pixels. Its map of sub-squares has sixteen times as many.
const LARGEST: usize = 1 << 20;

/// The shorter side, in pixels, up to which [`speck`] is for a picture as it is; it grows with
/// the side from there.
const SMALL: usize = 128;

/// The sub-squares that a shape must have: a pixel's worth. Where the pixels may carry marks of
/// a filter it is two: laid out as shapes, those are crumbs that average to the right colour,
/// two or three times as many as artists draw. `None` where the marks are known to be there.
pub(crate) fn speck(exact: Exact) -> Option<usize> {
    match exact {
        Exact::No => None,
        Exact::Perhaps => Some(2 * CELLS),
        Exact::Yes => Some(CELLS),
    }
}

/// The pixels that a shape must have in a picture whose pixels are marked by a codec: as many as
/// where they may be marked by a filter.
pub(crate) fn crumb(w: usize, h: usize) -> usize {
    2 * w.min(h).max(SMALL) / SMALL
}

/// How well the outline of the sub-squares is placed, in pixels.
const SIGMA: f64 = 0.03;

/// The boundaries of a `w` by `h` picture (`rgb` over white, `alpha` its opacity) with the
/// shapes that `faces` has no pixel for, and their symmetry. `faces` then has them too, and
/// `pal` the inks that were missing. `None`, with nothing changed, when the faces miss
/// nothing.
pub(crate) fn shapes(
    (w, h): (usize, usize),
    (rgb, alpha): (&[[f32; 3]], Option<&[f32]>),
    faces: &mut Faces,
    pal: &mut Palette,
    (speck, subpixel): (usize, Option<crate::Subpixel>),
) -> Option<(PlanarMap, Symmetry)> {
    let n = w * h;
    if n > LARGEST {
        return None;
    }
    let (ink_of, faces_of) = inks_of(faces);
    if faces_of.len() + shares::MOST_NEW > usize::from(u16::MAX) {
        return None;
    }
    let pixels: Vec<[f32; 4]> = (0..n)
        .map(|p| shares::over_white(rgb[p], alpha.map_or(1.0, |a| a[p])).map(|v| v as f32))
        .collect();
    let own: Vec<u16> = (faces.labels.iter())
        .map(|&l| ink_of[l as usize] as u16)
        .collect();
    let inks = faces_of.iter().map(|f| ink(faces, f[0])).collect();
    let read = Reading::new((w, h), &pixels, own, inks, &small(faces))?;

    // A drawing that is symmetric to the pixel and below it is laid out symmetrically.
    let mut mirrors = symmetry::mirrors_of(&faces.labels, &faces.color, w, h);
    mirrors.retain(|&m| read.has(m));
    let mut inside = place::layouts(&read, w, h, subpixel);
    place::mirror(&mut inside, (w, h), &mirrors);
    let new: Vec<shares::Colour> = (read.inks[read.known..].iter())
        .filter_map(|i| match i {
            Ink::Flat(c) => Some(*c),
            Ink::Ramp(..) => None,
        })
        .collect();

    let (fw, fh) = (w * U, h * U);
    let mut top = place::sub_squares(&inside, w, h);
    // Of the same length beside the picture, whatever its size: strips along an edge, a third of
    // a pixel wide, came out as dashes nobody can see.
    let least = speck * w.min(h).max(SMALL) / SMALL;
    crate::despeckle(&mut top, fw, fh, least);
    let (cells, src) = crate::split_components(&top, fw, fh);
    let mut map = planar::build(&cells, fw, fh, src.len());
    let on_grid = if mirrors.is_empty() {
        Symmetry::default()
    } else {
        symmetry::detect(&map, &cells, &src)
    };
    soften(&mut map, &cells, &src, w, &inside, &on_grid);
    // Its points are others now.
    let mut sym = symmetry::pair(&map, on_grid.mirrors);
    planar::refine_junctions(&mut map);
    symmetry::enforce(&mut map, &mut sym);
    thin(&mut map, &sym);
    (map.width, map.height) = (w, h);
    let sym = symmetry::pair(&map, sym.mirrors.iter().map(|&m| in_pixels(m)).collect());

    let (labels, from) = faces_from(&cells, &src, faces, &ink_of, &faces_of, w);
    faces.add(&new, pal);
    faces.keep(labels, &from);
    Some((map, sym))
}

/// The ink of every face, and the faces of every ink, the largest first. Faces of one fill
/// share an ink, and so do faces whose flat colours nobody can tell apart: the palette knows
/// a shadow that is cut into pieces by several names, a level or two apart.
fn inks_of(faces: &Faces) -> (Vec<usize>, Vec<Vec<usize>>) {
    /// Colours this close, in levels, are one.
    const ONE: f64 = 2.0;
    let alpha = |f: usize| faces.alpha.as_ref().map_or(1.0, |a| a[f]);
    let fades = |f: usize| faces.fade.get(f).is_some_and(Option::is_some);
    let mut size = vec![0usize; faces.fill.len()];
    for &l in &faces.labels {
        size[l as usize] += 1;
    }
    let mut order: Vec<usize> = (0..size.len()).collect();
    order.sort_by_key(|&f| (std::cmp::Reverse(size[f]), f));
    let mut ink_of = vec![0; size.len()];
    let mut faces_of: Vec<Vec<usize>> = Vec::new();
    // The inks cut from each palette entry, and those of one colour.
    let mut cut_from: Vec<Vec<usize>> = Vec::new();
    let mut flat: Vec<(usize, shares::Colour)> = Vec::new();
    for f in order {
        let entry = faces.color[f];
        cut_from.resize_with(cut_from.len().max(entry + 1), Vec::new);
        let colour = match faces.fill[f].model {
            FillModel::Flat(c) if !fades(f) => Some(shares::over_white(c, alpha(f))),
            _ => None,
        };
        let same = match colour {
            Some(c) => (flat.iter())
                .find(|(_, d)| c.iter().zip(d).all(|(a, b)| (a - b).abs() <= ONE))
                .map(|i| i.0),
            None => cut_from[entry].iter().copied().find(|&k| {
                let g = faces_of[k][0];
                faces.fill[g].model == faces.fill[f].model
                    && (alpha(g) - alpha(f)).abs() < 1e-6
                    && !fades(g)
                    && !fades(f)
            }),
        };
        let k = same.unwrap_or_else(|| {
            cut_from[entry].push(faces_of.len());
            flat.extend(colour.map(|c| (faces_of.len(), c)));
            faces_of.push(Vec::new());
            faces_of.len() - 1
        });
        faces_of[k].push(f);
        ink_of[f] = k;
    }
    (ink_of, faces_of)
}

/// The pixels of every face that is small enough to be an accident.
fn small(faces: &Faces) -> Vec<Vec<usize>> {
    /// The most pixels.
    const FEW: usize = 5;
    let mut of: Vec<Vec<usize>> = vec![Vec::new(); faces.fill.len()];
    for (p, &l) in faces.labels.iter().enumerate() {
        let of = &mut of[l as usize];
        if of.len() <= FEW {
            of.push(p);
        }
    }
    of.retain(|f| (1..=FEW).contains(&f.len()));
    of
}

/// The paint of a face.
fn ink(faces: &Faces, f: usize) -> Ink<'_> {
    let alpha = faces.alpha.as_ref().map_or(1.0, |a| a[f]);
    match (&faces.fill[f].model, faces.fade.get(f)) {
        (model, Some(Some(fade))) => Ink::Ramp(model, Opacity::Fade(&fade.alpha)),
        (FillModel::Flat(c), _) => Ink::Flat(shares::over_white(*c, alpha)),
        (model, _) => Ink::Ramp(model, Opacity::Even(alpha)),
    }
}

impl Faces {
    /// Add a face for each new ink, and the ink to the palette.
    fn add(&mut self, new: &[shares::Colour], pal: &mut Palette) {
        for c in new {
            let a = (c[3] / 255.0).clamp(0.0, 1.0);
            let rgb = [c[0], c[1], c[2]].map(|v| (v / 255.0 + 1.0 - a).clamp(0.0, 1.0) as f32);
            self.color.push(pal.rgb.len());
            pal.colors.push(rgb_to_oklab(rgb));
            pal.rgb.push(rgb);
            pal.weight.push(0.0);
            pal.alpha.push(a as f32);
            self.fill.push(FillFit {
                model: FillModel::Flat(rgb),
                chi2: 0.0,
                params: gradient::PARAMS_FLAT,
                cost: 0.0,
            });
            if let Some(alpha) = &mut self.alpha {
                alpha.push(a as f32);
                self.fade.push(None);
            }
        }
    }

    /// Make new face `i` the old face `from[i]`.
    fn keep(&mut self, labels: Vec<u16>, from: &[usize]) {
        self.labels = labels;
        self.fill = from.iter().map(|&f| self.fill[f].clone()).collect();
        self.color = from.iter().map(|&f| self.color[f]).collect();
        if let Some(alpha) = &mut self.alpha {
            *alpha = from.iter().map(|&f| alpha[f]).collect();
        }
        if !self.fade.is_empty() {
            self.fade = from.iter().map(|&f| self.fade[f].clone()).collect();
        }
    }
}

/// The face of every pixel, the one with most of its sub-squares; and the face each new one
/// was cut from, the one of its ink that it shares most with. A face of new ink `j` is cut
/// from the `j`-th face after the last.
fn faces_from(
    cells: &[u16],
    src: &[usize],
    faces: &Faces,
    ink_of: &[usize],
    faces_of: &[Vec<usize>],
    w: usize,
) -> (Vec<u16>, Vec<usize>) {
    let mut labels = Vec::with_capacity(faces.labels.len());
    let mut votes: Vec<Vec<(u16, usize)>> = vec![Vec::new(); src.len()];
    let vote = |v: &mut Vec<(u16, usize)>, f: u16, n: usize| match v.iter_mut().find(|e| e.0 == f) {
        Some(e) => e.1 += n,
        None => v.push((f, n)),
    };
    let most = |v: &[(u16, usize)]| {
        v.iter()
            .max_by_key(|e| (e.1, std::cmp::Reverse(e.0)))
            .map(|e| e.0)
    };
    let mut here = Vec::with_capacity(CELLS);
    for (p, &old) in faces.labels.iter().enumerate() {
        here.clear();
        for y in 0..U {
            for &f in &cells[(p / w * U + y) * w * U + p % w * U..][..U] {
                vote(&mut here, f, 1);
            }
        }
        for &(f, n) in &here {
            vote(&mut votes[f as usize], old, n);
        }
        labels.push(most(&here).unwrap_or(0));
    }
    let from = src.iter().zip(&mut votes).map(|(&k, votes)| {
        if k >= faces_of.len() {
            return faces.fill.len() + k - faces_of.len();
        }
        votes.retain(|v| ink_of[v.0 as usize] == k);
        most(votes).map_or(faces_of[k][0], usize::from)
    });
    let from = from.collect();
    (labels, from)
}

/// A mirror of the map of sub-squares, for the map in pixels.
fn in_pixels(m: Mirror) -> Mirror {
    let one = |k: i64| (k + 1) / U as i64 - 1;
    match m {
        Mirror::V(k) => Mirror::V(one(k)),
        Mirror::H(k) => Mirror::H(one(k)),
        Mirror::Rot180(x, y) => Mirror::Rot180(one(x), one(y)),
    }
}

/// Move every outline from the sides of the sub-squares to where its two inks are equally
/// strong: one point per side, and an open one's ends. A loop that is its own image begins
/// where it meets the axis.
fn soften(
    map: &mut PlanarMap,
    cells: &[u16],
    src: &[usize],
    w: usize,
    inside: &[Inside],
    sym: &Symmetry,
) {
    let fw = w * U;
    let ink = |(x, y): (usize, usize)| src[cells[y * fw + x] as usize] as u16;
    let lead = |i: u16, j: u16, (x, y): (usize, usize)| {
        inside[y / U * w + x / U].lead(i, j, y % U * U + x % U)
    };
    let cross = |a: Point, b: Point| {
        // The two sub-squares that this side separates.
        let mid = Point::new(0.5 * (a.x + b.x), 0.5 * (a.y + b.y));
        let (dx, dy) = if a.x == b.x { (0.5, 0.0) } else { (0.0, 0.5) };
        let (p, q) = (
            ((mid.x - dx).round() as usize, (mid.y - dy).round() as usize),
            ((mid.x + dx).round() as usize, (mid.y + dy).round() as usize),
        );
        let (i, j) = (ink(p), ink(q));
        let t = match (lead(i, j, p), lead(j, i, q)) {
            (Some(f), Some(g)) if f > 0.0 && g > 0.0 => 2.0 * f / (f + g) - 1.0,
            _ => 0.0,
        };
        Point::new(mid.x + t * dx, mid.y + t * dy)
    };
    for (k, e) in map.edges.iter_mut().enumerate() {
        if on_frame(e) {
            continue;
        }
        let mut grid = std::mem::take(&mut e.points);
        let n = grid.len();
        if e.closed {
            let mirrors = sym.self_mirrors(k);
            let axis = |p: &Point| {
                mirrors
                    .iter()
                    .any(|m| m.is_axis() && m.point(*p).dist(*p) < 1e-9)
            };
            let start = grid.iter().position(axis).unwrap_or(0);
            grid.rotate_left(start);
            e.points = (0..n).map(|i| cross(grid[i], grid[(i + 1) % n])).collect();
        } else {
            e.points.push(grid[0]);
            e.points.extend(grid.windows(2).map(|s| cross(s[0], s[1])));
            e.points.push(grid[n - 1]);
        }
        e.sigma = vec![0.5; e.points.len()];
    }
}

/// Whether an edge is a piece of the picture's frame.
fn on_frame(e: &planar::Edge) -> bool {
    e.left == u16::MAX || e.right == u16::MAX
}

/// Bring the map to pixels, one point per pixel of outline: the average of four.
///
/// A loop is cut into an even number of parts, and one that is another's image is copied from
/// it, because the two may begin at different places. What was symmetric stays so.
fn thin(map: &mut PlanarMap, sym: &Symmetry) {
    let back = |p: Point| {
        let one = |v: f64| (v + 0.5) / U as f64 - 0.5;
        Point::new(one(p.x), one(p.y))
    };
    let parts = |n: usize, per: usize| (n as f64 / per as f64).round() as usize;
    for k in 0..map.edges.len() {
        let e = &map.edges[k];
        if on_frame(e) {
            // The frame is straight between its corners, and those lie between pixels.
            let (last, e) = (e.points.len() - 1, &mut map.edges[k]);
            let between =
                |p: &Point| (p.x + 0.5) % U as f64 == 0.0 && (p.y + 0.5) % U as f64 == 0.0;
            let kept = |i: usize, p: &Point| between(p) || (!e.closed && (i == 0 || i == last));
            let points: Vec<Point> = (e.points.iter().enumerate())
                .filter(|(i, p)| kept(*i, p))
                .map(|(_, p)| back(*p))
                .collect();
            e.sigma.truncate(points.len());
            e.points = points;
            continue;
        }
        let points = match sym.mirror_of(k) {
            Some((m, pair)) if e.closed => {
                let m = in_pixels(m);
                let of = map.edges[pair.edge].points.iter().map(|&p| m.point(p));
                if pair.rev {
                    of.rev().collect()
                } else {
                    of.collect()
                }
            }
            _ => {
                let pts: Vec<Point> = e.points.iter().map(|&p| back(p)).collect();
                match &pts[..] {
                    [first, inner @ .., last] if !e.closed => {
                        let n = parts(inner.len(), U).max(1).min(inner.len());
                        let mut out = vec![*first];
                        out.extend(averages(inner, n));
                        out.push(*last);
                        out
                    }
                    _ => averages(&pts, 2 * parts(pts.len(), 2 * U).max(2)),
                }
            }
        };
        let e = &mut map.edges[k];
        e.sigma = vec![SIGMA; points.len()];
        e.points = points;
    }
}

/// The averages of `parts` equal stretches of a row of points, those on a border between two
/// counted in both, in part.
fn averages(pts: &[Point], parts: usize) -> Vec<Point> {
    let long = pts.len() as f64 / parts as f64;
    (0..parts)
        .map(|j| {
            let (from, to) = (j as f64 * long, (j + 1) as f64 * long);
            let (mut x, mut y, mut sum) = (0.0, 0.0, 0.0);
            for (i, p) in pts
                .iter()
                .enumerate()
                .take(to.ceil() as usize)
                .skip(from as usize)
            {
                let part = (to.min(i as f64 + 1.0) - from.max(i as f64)).max(0.0);
                x += part * p.x;
                y += part * p.y;
                sum += part;
            }
            Point::new(x / sum, y / sum)
        })
        .collect()
}
