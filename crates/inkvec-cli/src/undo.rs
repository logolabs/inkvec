//! What was done to the picture after it was drawn, undone.
//!
//! The tracer reads a pixel as the average of what it covers, which is how a renderer makes
//! one. Most pictures have been through more: resized with a filter that looks beyond the
//! pixel, or saved as a JPEG. A resize leaves pale or dark lines beside every edge and widens
//! the edge itself; a JPEG leaves ripples. Taken for part of the drawing they become extra
//! colours, thin false shapes and wavering outlines.
//!
//! No filter over the picture tells such marks from the drawing's own detail. But what a
//! resize or a JPEG does to a *drawing* is arithmetic: do it again and see. So the picture is
//! traced quickly, and the trace is drawn twice, once as a renderer would (`S`) and once
//! through the same filter and codec (`D(S)`). The difference is what the damage does to a
//! drawing like this one, and it is taken out:
//!
//! ```text
//! repaired = picture + S − D(S)
//! ```
//!
//! Where the quick trace is right this leaves exactly what the renderer made. Where it is
//! wrong about a detail, the picture's own pixels stay, with as much damage as they had there.
//! With one exception, which is seen to: a codec rounds faint steps away, so a JPEG allows some that
//! the quick trace made up in a soft shading ([`without_steps_unseen`]).
//!
//! What the codec does to the drawing is also how far the repaired picture may still be off, and is
//! handed on with it ([`inkvec_trace::CodecNoise`]).
//!
//! The codec is read from the file ([`jpeg::Codec`]). The filter is not written anywhere, so it is
//! measured ([`measure`]): how much of each known filter, together, explains best how the
//! picture differs from `S`. A picture that shows no filter is left alone, to the last bit.
//!
//! Method from: M. Irani, S. Peleg, "Improving resolution by image registration", CVGIP:
//! Graphical Models and Image Processing 53(3), 1991, 231–239 (iterative back-projection:
//! simulate how the picture was made from the current estimate, and correct the estimate by
//! what the simulation misses). There the estimate is a finer picture; here it is a drawing,
//! which brings the knowledge that shapes have clean edges and flat colours.

pub mod jpeg;
mod render;

use crate::args::{Args, TraceMode};
use inkvec_sr::Mode;
use inkvec_trace::{CodecNoise, Exact, Rgba};
use jpeg::{brightness, Codec};
use render::{Px, Sampled, FILTERS};
use std::sync::Arc;

/// With no more wide edges than this ([`Edges`]) no filter is looked for.
const WIDE: f64 = 0.25;
/// With more than this a filter is looked for harder.
const SURELY_WIDE: f64 = 0.6;
/// With more bare edges than this a picture is not what a renderer makes.
const BARE: f64 = 0.1;
/// A filter's marks count as evidence from this many levels on.
const MARK: f32 = 4.0;
/// Samples a filter must be seen in where the drawing has one colour only.
const EVIDENCE: usize = 30;
/// And what part they must be of all samples compared.
const SHARE: f64 = 0.15;
/// How well those samples must agree with the filter: 1 is exactly.
const AGREE: std::ops::RangeInclusive<f64> = 0.5..=2.5;
/// The most samples a filter is measured on.
const MOST: usize = 8192;
/// The least amount of filter worth undoing.
const LEAST: f64 = 0.4;
/// A picture is exact if where the drawing has one colour only there is less filter than this,
const TRACE: f64 = 0.25;
/// and at least this part of those samples
const STILL: f64 = 0.45;
/// is no further from the drawing than this, in levels.
const ROUNDED: f64 = 1.5;
/// And a repaired picture is exact if this part of them is.
const MENDED: f64 = 0.6;

/// The most pixels of a picture that is traced in full a second time because the first could not
/// tell. Larger ones are seldom so dense, and it would double their time.
const AGAIN: usize = 128 * 128;

/// Pixels to a side of a block that a JPEG is judged by.
const BLOCK: usize = 8;
/// A JPEG is repaired a second time, from a full trace, if the quick one explains it badly: if in
/// more than this part of its blocks the trace, damaged as the picture was, differs by over a level
/// ([`unlike`]).
const UNLIKE: f64 = 0.3;
/// And only if there is much to gain: as many gradients in the quick trace as this, or none and
/// as many shapes as [`SHAPES`]. A second repair takes half as long again as all the rest, and three
/// quarters if there is shading. Of the gate's 246 JPEGs 39 are above [`UNLIKE`], and 13 are
/// repaired again. Counted in their Fast drawings, 11 of the 39 have four gradients or more: those
/// gain most. The 15 with one to three came out no better on the whole.
const SHADINGS: usize = 4;
/// The least shapes for a drawing without a gradient. The 5 with 20 shapes or more get outlines
/// 0.1° straighter, and `synthetic/mosaic_grid6` 0.2°; the 8 with ten or fewer 0.05°.
const SHAPES: usize = 16;

/// How much of each filter a picture went through.
type Amounts = [f64; FILTERS];

/// What a drawing says about the picture it was traced from.
enum Look {
    /// Something was done to it, and this is the picture without; whether that leaves nothing (for a
    /// JPEG: whether it is not to be repaired again, by [`UNLIKE`] and [`worth_more`]);
    /// and for a JPEG, how far off it may still be.
    Damaged(Rgba, bool, Option<CodecNoise>),
    /// Nothing was: its pixels are the averages of what they cover.
    Exact,
    /// Neither can be told.
    Unclear,
}

/// What became of a picture that something may have been done to.
pub(crate) enum Outcome<T> {
    /// Nothing was done to it that is known here; and if it is `exact`, nothing at all.
    AsItCame { exact: Exact },
    /// Something may have been done to it, but nothing that is known here, and to find out it
    /// was traced already.
    Traced(T),
    /// The picture with the damage taken out, the settings to trace it with, and a line for
    /// the stage log.
    Repaired(Rgba, Box<Args>, String),
}

/// Undo what was done to `img`, if anything was. `trace` makes the drawings that takes (and
/// `svg` reads them), with settings that `price` puts in a picture's own units.
///
/// A quick trace comes first. It is itself some way off, and on a resized picture only halves
/// the damage; so the picture is repaired once more, from a full trace of the first repair. If
/// that better drawing shows no filter after all, there was none. A JPEG is repaired once more only
/// where the quick trace explains it badly and that is worth the time ([`UNLIKE`], [`SHADINGS`]). And if the quick trace is too far off to show
/// anything, on a picture whose edges say that something was done, a full trace of the
/// picture as it came is asked instead: were nothing found, it would be needed anyway.
///
/// A picture that nothing was done to is one in which shapes finer than a pixel can be looked
/// for (`inkvec_trace::ColorOptions::exact_pixels`). They are looked for too, with more care, where
/// neither the quick nor the full trace can tell: those are small and dense pictures, and it is
/// the thin shapes the traces lack that make them unfit to tell.
pub(crate) fn undone<T, E>(
    img: &Rgba,
    args: &Args,
    price: impl Fn(&Rgba, Args) -> Args,
    trace: impl Fn(Rgba, &Args) -> Result<T, E>,
    svg: impl Fn(&T) -> &str,
) -> Result<Outcome<T>, E> {
    let codec = args
        .codec
        .as_ref()
        .filter(|c| c.size() == (img.width, img.height));
    let Edges { mut wide, bare } = Edges::of(img);
    match codec {
        Some(_) => wide = 1.0,
        // Damage of a kind that is not known here.
        None if args.lossy == Mode::On => return Ok(Outcome::AsItCame { exact: Exact::No }),
        None => {}
    }
    let as_it_came = |exact: Exact| Outcome::AsItCame {
        exact: if bare <= BARE { exact } else { Exact::No },
    };
    if wide <= WIDE {
        return Ok(as_it_came(Exact::Yes));
    }
    let mut sw = inkvec_trace::Stopwatch::start();
    let repaired = |img: Rgba, exact_pixels: bool, noise: Option<CodecNoise>| {
        let args = Args {
            undone: codec.is_some(),
            codec_noise: noise.map(Arc::new),
            exact_pixels: if exact_pixels { Exact::Yes } else { Exact::No },
            ..args.clone()
        };
        let what = if codec.is_some() {
            "a JPEG"
        } else {
            "a resize"
        };
        let note = format!("  undo          took out the marks of {what}");
        Outcome::Repaired(img.clone(), Box::new(price(&img, args)), note)
    };
    let quiet = Args {
        quiet: true,
        draft: true,
        ..args.clone()
    };
    let quick = Args {
        mode: TraceMode::Fast,
        ..quiet.clone()
    };
    let first = look(img, svg(&trace(img.clone(), &quick)?), codec);
    sw.mark("undo");
    match first {
        Look::Damaged(first, true, noise) if codec.is_some() => Ok(repaired(first, false, noise)),
        Look::Damaged(first, _, noise) if codec.is_some() => {
            let better = Args {
                undone: true,
                codec_noise: (noise.clone()).map(|n| Arc::new(n.for_a_draft())),
                exact_pixels: Exact::No,
                // Neither changes what is seen of a drawing by more than a pixel here and there.
                no_repair: true,
                detect_strokes: false,
                ..quiet
            };
            let drawing = trace(first.clone(), &price(&first, better))?;
            let second = look(img, svg(&drawing), codec);
            sw.mark("undo");
            Ok(match second {
                Look::Damaged(second, _, noise) => repaired(second, false, noise),
                _ => repaired(first, false, noise),
            })
        }
        Look::Damaged(first, ..) => {
            let drawing = trace(first.clone(), &price(&first, quiet))?;
            let second = look(img, svg(&drawing), None);
            sw.mark("undo");
            Ok(match second {
                Look::Damaged(second, exact, _) => repaired(second, exact, None),
                Look::Exact => as_it_came(Exact::Yes),
                Look::Unclear => as_it_came(Exact::Perhaps),
            })
        }
        Look::Unclear if codec.is_none() && wide > SURELY_WIDE => {
            let drawing = trace(img.clone(), args)?;
            let first = look(img, svg(&drawing), None);
            sw.mark("undo");
            Ok(match first {
                Look::Damaged(first, exact, _) => repaired(first, exact, None),
                // Traced already, but not as what it is, or may be.
                Look::Exact if bare <= BARE => as_it_came(Exact::Yes),
                Look::Unclear if bare <= BARE && img.width * img.height <= AGAIN => {
                    as_it_came(Exact::Perhaps)
                }
                _ => Outcome::Traced(drawing),
            })
        }
        _ if codec.is_some() => Ok(as_it_came(Exact::No)),
        Look::Exact => Ok(as_it_came(Exact::Yes)),
        Look::Unclear => Ok(as_it_came(Exact::Perhaps)),
    }
}

/// How wide the edges of a picture are.
struct Edges {
    /// What part of them is wider than a renderer makes them.
    wide: f64,
    /// What part of those that are not upright has no mixed pixel at all.
    bare: f64,
}

impl Edges {
    /// A renderer mixes the two colours of an edge in the pixels the edge crosses. Along a
    /// row, a straight edge crosses `1 + t` of them on average, `t` how many rows it climbs
    /// per pixel (up to 1: a steeper edge is met along the columns). A filter that is `s`
    /// pixels wide mixes `s` times as many. So the pixels between one flat stretch and the
    /// next are counted, and divided by `1 + t`: about 1 on an exact picture, 2 after a linear
    /// filter, and more after the others. This only saves work, for it is quick and most
    /// pictures are exact. Of 1,406 exact icons at 128 px 3 in 10 have more than [`WIDE`], at
    /// 512 px 1 in 10; [`measure`] decides about those.
    ///
    /// A picture that was made smaller by leaving pixels out, or the way OpenCV does unless
    /// told otherwise, has edges that are too narrow instead: colour stands beside colour.
    /// Only an upright edge, or one on the border of two pixels, does that in a render. At
    /// 128 px it is 1 edge in 4 or more there, and more than [`BARE`] in 4 % of the exact
    /// icons, nearly all of them made of rectangles.
    fn of(img: &Rgba) -> Self {
        /// Pixels in a flat stretch.
        const FLAT: usize = 3;
        /// The least contrast of an edge worth looking at, in levels.
        const CONTRAST: i32 = 48;
        /// Lines looked at in each direction, at most.
        const LINES: usize = 200;
        let (w, h) = (img.width, img.height);
        let px: Vec<[i32; 4]> = (img.data.as_chunks::<4>().0.iter())
            .map(|c| {
                [c[0] * c[3], c[1] * c[3], c[2] * c[3], c[3]].map(|v| (v * 255.0 + 0.5) as i32)
            })
            .collect();
        let (mut mixed, mut wide) = (0usize, 0usize);
        let (mut slanted, mut bare) = (0usize, 0usize);
        for (along, lines, (step, stride)) in [(w, h, (1, w)), (h, w, (w, 1))] {
            for line in (1..lines.saturating_sub(1)).step_by(lines.div_ceil(LINES)) {
                let at = |i: usize, side: usize| &px[(line + side - 1) * stride + i * step];
                // The last flat stretch ended here; this many pixels have been alike up to now.
                let (mut end, mut alike) = (None::<usize>, 1);
                for i in 1..along {
                    alike = if at(i, 1) == at(i - 1, 1) {
                        alike + 1
                    } else {
                        1
                    };
                    if alike < FLAT {
                        continue;
                    }
                    let start = i + 1 - FLAT;
                    if let Some(e) = end.filter(|e| start > *e) {
                        let (a, b) = (at(e, 1), at(start, 1));
                        let k = (0..4).max_by_key(|k| (b[*k] - a[*k]).abs()).unwrap_or(0);
                        if (b[k] - a[k]).abs() >= CONTRAST {
                            let (mut climb, mut run) = (0, 0);
                            for j in e.max(1)..=start.min(along - 2) {
                                run += (at(j + 1, 1)[k] - at(j - 1, 1)[k]).abs();
                                climb += (at(j, 2)[k] - at(j, 0)[k]).abs();
                            }
                            let between = (start - e - 1) as i32;
                            if climb <= run {
                                // More than 1.2 (1 + climb / run) pixels.
                                mixed += usize::from(between > 0);
                                wide += usize::from(10 * between * run > 12 * (run + climb));
                                if 10 * climb >= run {
                                    slanted += 1;
                                    bare += usize::from(between == 0);
                                }
                            }
                        }
                    }
                    end = Some(i);
                }
            }
        }
        Self {
            wide: wide as f64 / mixed.max(1) as f64,
            bare: bare as f64 / slanted.max(1) as f64,
        }
    }
}

/// Compare `picture` with `svg`, a trace of it (or of an earlier repair of it) on the same grid
/// of pixels. `codec` is the JPEG it was read from, if it was one.
fn look(picture: &Rgba, svg: &str, codec: Option<&Codec>) -> Look {
    let (w, h) = (picture.width, picture.height);
    let Some(drawn) = render::sample(svg, w, h) else {
        return Look::Unclear;
    };
    let seen: Vec<Px> = (picture.data.as_chunks::<4>().0.iter())
        .map(|c| {
            let a = c[3] * 255.0;
            [c[0] * a, c[1] * a, c[2] * a, a]
        })
        .collect();
    let (mark, mended, noise) = match codec {
        Some(codec) => {
            let (mark, noise, unlike) = codec_marks(&seen, &drawn, codec);
            let enough = unlike < UNLIKE || !worth_more(svg);
            (mark, enough, Some(noise))
        }
        None => match measure(&seen, &drawn) {
            Verdict::Filter(amounts, mended) => {
                (filter_marks(&seen, &drawn, &amounts), mended, None)
            }
            Verdict::Exact => return Look::Exact,
            Verdict::Unclear => return Look::Unclear,
        },
    };
    let mut out = picture.clone();
    let colours = out.data.as_chunks_mut::<4>().0;
    for ((c, p), m) in colours.iter_mut().zip(&seen).zip(&mark) {
        if m.iter().all(|v| v.abs() < 1e-3) {
            continue;
        }
        let level = |v: f32| v.round().clamp(0.0, 255.0) / 255.0;
        let a = (p[3] - m[3]).clamp(0.0, 255.0);
        if a > 0.0 {
            for k in 0..3 {
                c[k] = level((p[k] - m[k]) / a * 255.0);
            }
        }
        c[3] = level(a);
    }
    Look::Damaged(out, mended, noise)
}

/// A premultiplied colour, kept to what can be stored.
fn held(p: Px) -> Px {
    let a = p[3].clamp(0.0, 255.0);
    [
        p[0].clamp(0.0, a),
        p[1].clamp(0.0, a),
        p[2].clamp(0.0, a),
        a,
    ]
}

/// `amounts` of the filters' changes, added up.
fn blend(change: &[Px; FILTERS], amounts: &Amounts) -> Px {
    let mut out = [0.0; 4];
    for (c, a) in change.iter().zip(amounts) {
        for k in 0..4 {
            out[k] += c[k] * *a as f32;
        }
    }
    out
}

fn plus(a: Px, b: Px) -> Px {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]]
}

/// What the filter adds to every pixel of the drawing.
fn filter_marks(seen: &[Px], drawn: &Sampled, amounts: &Amounts) -> Vec<Px> {
    let mut out = vec![[0.0; 4]; seen.len()];
    for n in &drawn.near {
        let exact = drawn.exact[n.at];
        let (a, b) = (held(plus(exact, blend(&n.change, amounts))), held(exact));
        out[n.at] = [a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]];
    }
    out
}

/// The drawing, with the picture itself wherever the drawing has a step that the picture does not.
///
/// The repair keeps the drawing wherever the file allows it, and in a soft shading a file allows
/// much: the codec rounds away what is faint. A quick trace cuts such a shading into strips, and the
/// steps between them would be stamped into the picture. But a step that is there shows. It climbs
/// in one pixel, or two, and a shading in many: so around every step the climb of the picture is
/// projected on that of the drawing, and with less than `SHOWN` of it the step is not there. What stays of
/// the strip beyond then ends in a lesser step, so this is done until none is left.
fn without_steps_unseen(seen: &[Px], drawn: &[Px], (w, h): (usize, usize)) -> Vec<Px> {
    /// The part of a step that has to show. At 0.35 the 62 JPEGs of the set it was chosen on have 30
    /// flaws, at 0.5 they have 40, and 48 without this.
    const SHOWN: f32 = 0.35;
    /// Steps of fewer levels than this, over all colours, are left.
    const FAINT: f32 = 2.0;
    /// How far around a step is looked, px.
    const REACH: usize = 2;
    /// The most times it is done.
    const ROUNDS: usize = 24;
    let mut out = drawn.to_vec();
    for _ in 0..ROUNDS {
        let (mut both, mut own) = (vec![0.0f32; w * h], vec![0.0f32; w * h]);
        let mut any = false;
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                for j in [(x + 1 < w).then_some(i + 1), (y + 1 < h).then_some(i + w)] {
                    let Some(j) = j else { continue };
                    let (mut b, mut o) = (0.0, 0.0);
                    for k in 0..3 {
                        let d = out[j][k] - out[i][k];
                        b += d * (seen[j][k] - seen[i][k]);
                        o += d * d;
                    }
                    if o > FAINT * FAINT {
                        (both[i], own[i]) = (both[i] + b, own[i] + o);
                        any = true;
                    }
                }
            }
        }
        if !any {
            break;
        }
        let steps: Vec<usize> = (0..w * h).filter(|&i| own[i] > 0.0).collect();
        let around = |i: usize| {
            let (x, y) = (i % w, i / w);
            let (xs, ys) = (
                x.saturating_sub(REACH)..(x + REACH + 1).min(w),
                y.saturating_sub(REACH)..(y + REACH + 1).min(h),
            );
            ys.flat_map(move |y| xs.clone().map(move |x| y * w + x))
        };
        let mut changed = false;
        for &i in &steps {
            let (b, o) = around(i).fold((0.0, 0.0), |(b, o), j| (b + both[j], o + own[j]));
            if b < SHOWN * o {
                for j in around(i) {
                    changed |= out[j][..3] != seen[j][..3];
                    out[j] = seen[j];
                }
            }
        }
        if !changed {
            break;
        }
    }
    out
}

/// What the filter and the codec together add to every pixel of the drawing, how much of that
/// is the codec's, and in what part of the blocks the drawing, damaged like it, is not `seen`.
fn codec_marks(seen: &[Px], drawn: &Sampled, codec: &Codec) -> (Vec<Px>, CodecNoise, f64) {
    // The file was resized before it was saved, so each filter is compared as the codec
    // leaves it: in brightness, which a JPEG keeps best.
    let light = |p: &Px| brightness([p[0], p[1], p[2]]);
    let exact = without_steps_unseen(seen, &drawn.exact, codec.size());
    let flat: Vec<f32> = exact.iter().map(light).collect();
    let mut each: [Vec<f32>; FILTERS] = std::array::from_fn(|f| {
        let mut plane = flat.clone();
        for n in &drawn.near {
            plane[n.at] += light(&n.change[f]);
        }
        codec.pass_brightness(&plane)
    });
    let plain = codec.pass_brightness(&flat);
    for each in &mut each {
        for (e, p) in each.iter_mut().zip(&plain) {
            *e -= p;
        }
    }
    let mut samples = Vec::new();
    for n in &drawn.near {
        let most = n.change.iter().fold(0.0f32, |m, c| m.max(light(c).abs()));
        let v = light(&seen[n.at]);
        if most > 2.0 * MARK && v > 1.0 && v < 254.0 {
            samples.push((
                std::array::from_fn(|f| f64::from(each[f][n.at])),
                f64::from(v - plain[n.at]),
            ));
        }
    }
    let amounts = regress(&samples);
    let mut filtered: Vec<[f32; 3]> = exact.iter().map(|e| [e[0], e[1], e[2]]).collect();
    for n in &drawn.near {
        let v = held(plus(exact[n.at], blend(&n.change, &amounts)));
        filtered[n.at] = [v[0], v[1], v[2]];
    }
    let passed = codec.pass(&filtered);
    let less = |a: &[f32; 3], b: &[f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let change: Vec<[f32; 3]> = (passed.iter().zip(&filtered))
        .map(|(a, b)| less(a, b))
        .collect();
    let marks = (exact.iter().zip(&passed))
        .map(|(e, t)| [t[0] - e[0], t[1] - e[1], t[2] - e[2], 0.0])
        .collect();
    let noise = CodecNoise::new(codec.size(), codec.blocks(), &change);
    (marks, noise, unlike(seen, &passed, codec.size()))
}

/// Whether a drawing has enough in it for a second repair ([`SHADINGS`], [`SHAPES`]).
fn worth_more(svg: &str) -> bool {
    match svg.matches("Gradient id=").count() {
        0 => {
            let shapes = ["<path", "<circle", "<ellipse", "<rect", "<polygon"];
            shapes.iter().map(|s| svg.matches(s).count()).sum::<usize>() >= SHAPES
        }
        shadings => shadings >= SHADINGS,
    }
}

/// The part of the blocks of 8 by 8 pixels in which two pictures differ by more than a level, as the
/// root of the mean square over pixels and channels.
fn unlike(a: &[Px], b: &[[f32; 3]], (w, h): (usize, usize)) -> f64 {
    let across = w.div_ceil(BLOCK);
    let mut blocks = vec![(0.0f64, 0u32); across * h.div_ceil(BLOCK)];
    for (i, (a, b)) in a.iter().zip(b).enumerate() {
        let of = &mut blocks[i / w / BLOCK * across + i % w / BLOCK];
        let off = (0..3).map(|k| f64::from(a[k] - b[k]).powi(2)).sum::<f64>();
        *of = (of.0 + off, of.1 + 3);
    }
    let over = blocks.iter().filter(|b| b.0 > f64::from(b.1)).count();
    over as f64 / blocks.len().max(1) as f64
}

/// What the marks beside the edges say.
enum Verdict {
    /// The picture went through these, and whether they are all that it went through.
    Filter(Amounts, bool),
    /// It went through none.
    Exact,
    /// Too little to go by, or too much that nothing here explains.
    Unclear,
}

/// Which filter `seen` went through, judged by the marks beside the edges of `drawn`.
///
/// Every filter widens an edge or overshoots beside it. A quick trace is a little off in
/// places, and that too looks like a mark; but only on the pixels the edge crosses. So the
/// amounts are fitted to all marks, and believed only if the pixels that the drawing fills
/// with a single colour agree: there an exact picture shows that colour and nothing else. And
/// if enough of those show just that, the picture is exact. Of 443 exact icons that were
/// looked at, a quick trace says so of 351 and calls none filtered in the end; of 351 that
/// were resized with a filter known here it calls none exact.
///
/// They also tell how well it worked. A filter may have run on light and not on levels, or
/// something else been done as well; then they are still off after the repair.
fn measure(seen: &[Px], drawn: &Sampled) -> Verdict {
    let mut marks = Vec::new();
    let mut pure = Vec::new();
    for n in &drawn.near {
        let (p, e) = (seen[n.at], drawn.exact[n.at]);
        for k in 0..4 {
            // What overshoots the scale is cut off there and says nothing.
            let top = if k == 3 { 255.0 } else { p[3] };
            let most = n.change.iter().fold(0.0f32, |m, c| m.max(c[k].abs()));
            if most > MARK && p[k] > 0.5 && p[k] < top - 0.5 {
                let x: [f64; FILTERS] = std::array::from_fn(|f| f64::from(n.change[f][k]));
                let mark = (x, f64::from(p[k] - e[k]));
                marks.push(mark);
                if n.pure {
                    pure.push(mark);
                }
            }
        }
    }
    let enough = |n: usize| n >= EVIDENCE && n as f64 >= SHARE * marks.len() as f64;
    let total = |amounts: &Amounts| amounts.iter().sum::<f64>();
    // What part of the pixels of one colour show what they should after some change.
    let quiet = |change: &dyn Fn(&[f64; FILTERS]) -> f64| {
        let near = pure
            .iter()
            .filter(|(x, y)| (y - change(x)).abs() <= ROUNDED);
        near.count() as f64 / pure.len().max(1) as f64
    };
    let amounts = regress(&marks);
    if total(&amounts) >= LEAST {
        let told = |x: &[f64; FILTERS]| x.iter().zip(&amounts).map(|(x, a)| x * a).sum::<f64>();
        let mut agree: Vec<f64> = (pure.iter())
            .map(|(x, y)| (told(x), y))
            .filter(|(told, _)| told.abs() > 2.0)
            .map(|(told, y)| y / told)
            .collect();
        if enough(agree.len()) {
            let half = agree.len() / 2;
            let median = *agree.select_nth_unstable_by(half, f64::total_cmp).1;
            if AGREE.contains(&median) {
                let mended = quiet(&|x| told(x)) >= MENDED;
                return Verdict::Filter(amounts, mended);
            }
        }
    }
    if enough(pure.len()) && quiet(&|_| 0.0) >= STILL && total(&regress(&pure)) < TRACE {
        return Verdict::Exact;
    }
    Verdict::Unclear
}

/// The amounts, none negative and at most one in all, that best explain the samples (each
/// filter's change, and the change seen); samples that nothing explains count for little.
///
/// Method from: iteratively reweighted least squares with Geman–McClure weights (S. Geman, D.
/// McClure, "Statistical methods for tomographic image reconstruction", Bulletin of the
/// International Statistical Institute 52(4), 1987, 5–21), the scale the samples' own median
/// deviation.
fn regress(samples: &[([f64; FILTERS], f64)]) -> Amounts {
    let mut amounts = [0.0; FILTERS];
    if samples.len() < EVIDENCE {
        return amounts;
    }
    // More samples than this say nothing new.
    let samples: Vec<_> = samples
        .iter()
        .step_by(samples.len().div_ceil(MOST))
        .collect();
    let mut weight = vec![1.0f64; samples.len()];
    for _ in 0..10 {
        let (mut a, mut b) = ([[0.0; FILTERS]; FILTERS], [0.0; FILTERS]);
        for ((x, y), w) in samples.iter().copied().zip(&weight) {
            for i in 0..FILTERS {
                b[i] += w * x[i] * y;
                for j in 0..FILTERS {
                    a[i][j] += w * x[i] * x[j];
                }
            }
        }
        amounts = bounded(&a, &b);
        let miss = |x: &[f64; FILTERS], y: f64| {
            y - x.iter().zip(&amounts).map(|(x, a)| x * a).sum::<f64>()
        };
        let mut off: Vec<f64> = samples.iter().map(|(x, y)| miss(x, *y).abs()).collect();
        let half = off.len() / 2;
        let median = *off.select_nth_unstable_by(half, f64::total_cmp).1;
        let scale = 2.0 * (1.4826 * median).max(0.7);
        for ((x, y), w) in samples.iter().copied().zip(&mut weight) {
            let e = miss(x, *y) / scale;
            *w = 1.0 / ((1.0 + e * e) * (1.0 + e * e));
        }
    }
    amounts
}

/// The minimiser of `½ vᵀa v − bᵀv` over `v ≥ 0`, `Σv ≤ 1`: the best of all ways to choose which
/// amounts are zero and whether the sum is at its limit.
fn bounded(a: &[[f64; FILTERS]; FILTERS], b: &Amounts) -> Amounts {
    let mut best = ([0.0; FILTERS], 0.0);
    for set in 1u32..1 << FILTERS {
        for full in [false, true] {
            // The free amounts' equations, with a multiplier for the sum if it is full.
            let mut m = [[0.0; FILTERS + 2]; FILTERS + 1];
            for i in 0..FILTERS {
                if set >> i & 1 == 0 {
                    m[i][i] = 1.0;
                    continue;
                }
                for j in 0..FILTERS {
                    if set >> j & 1 == 1 {
                        m[i][j] = a[i][j];
                    }
                }
                m[i][i] += 1e-9 * (1.0 + a[i][i]);
                m[i][FILTERS + 1] = b[i];
                if full {
                    m[i][FILTERS] = 1.0;
                    m[FILTERS][i] = 1.0;
                }
            }
            if full {
                m[FILTERS][FILTERS + 1] = 1.0;
            } else {
                m[FILTERS][FILTERS] = 1.0;
            }
            let Some(z) = eliminate(m) else { continue };
            let v: Amounts = std::array::from_fn(|i| z[i]);
            if v.iter().any(|&v| v < -1e-9) || v.iter().sum::<f64>() > 1.0 + 1e-9 {
                continue;
            }
            let mut cost = 0.0;
            for i in 0..FILTERS {
                cost -= b[i] * v[i];
                for j in 0..FILTERS {
                    cost += 0.5 * v[i] * a[i][j] * v[j];
                }
            }
            if cost < best.1 {
                best = (v, cost);
            }
        }
    }
    best.0
}

/// Solve a small system of equations, the last column its right-hand side.
fn eliminate(mut m: [[f64; FILTERS + 2]; FILTERS + 1]) -> Option<[f64; FILTERS + 1]> {
    const N: usize = FILTERS + 1;
    for c in 0..N {
        let p = (c..N).max_by(|&i, &j| m[i][c].abs().total_cmp(&m[j][c].abs()))?;
        if m[p][c].abs() < 1e-12 {
            return None;
        }
        m.swap(c, p);
        let pivot = m[c];
        for (r, row) in m.iter_mut().enumerate() {
            if r != c {
                let f = row[c] / pivot[c];
                for (v, p) in row.iter_mut().zip(&pivot) {
                    *v -= f * p;
                }
            }
        }
    }
    Some(std::array::from_fn(|i| m[i][N] / m[i][i]))
}

#[cfg(test)]
mod tests;
