//! Transparency carried natively: an ink is a colour *and* an opacity, and the transparent
//! ground is an ink like any other.
//!
//! The classic path composites the image onto a white matte and traces what is left, so a
//! white mark on a transparent ground is one flat colour, a translucent wash is baked into
//! whatever it resembles, and a glow becomes a colour ramp towards the matte. Here nothing
//! is thrown away: every pixel is kept as its colour over white `W` together with its alpha
//! `a`. That pair is an invertible transform of premultiplied RGBA (`W = P + (1 − a)` with
//! `P = s·a` the premultiplied colour), so an anti-aliased pixel between two inks is still
//! a straight-line blend of them in all four channels -- between two opaque inks, between
//! an ink and the clear ground, or at a junction of both -- and every stage that unmixes
//! linearly needs one more channel and nothing else.
//!
//! Perceptual comparisons use the colour over two grounds: `W` over white and
//! `K = W − (1 − a)(1 − g)` over a second, grey ground `g` ([`SECOND_GROUND`], mid-grey;
//! the names `k` and [`over_black`] date from when that ground was black). Two inks are
//! one ink only if they look the same over both. For an opaque colour `K = W` and this is
//! plain OKLab distance; white paint and the clear ground are as far apart as white and
//! mid-grey.
//!
//! Opaque input never reaches this module. `trace_color_full_with_alpha` dispatches here
//! only when the caller asked for native alpha and the source has transparency, so the
//! classic path is untouched by construction.
//!
//! # Mirrors of the classic path, and why they are forks
//!
//! Most of this module is a four-channel (or two-ground) copy of a classic function:
//!
//! | here | classic | what changes |
//! |---|---|---|
//! | [`trace_color`] | [`crate::trace_color_full_with_alpha`] | the stages below, plus `merge_fades` (in `native/fade.rs`) |
//! | [`extract_palette`] | [`color::extract_palette_mdl`] | [`Ink2`] points; the clear ink is not counted against `max_colors` and does not use up the rarity exemption; a translucent candidate needs an interior; the representation test measures in six coordinates with the clear ground always among the inks |
//! | [`label_image`] | [`color::label_image`] | [`Ink2::dist`] |
//! | `palette::frequency_modes` | `color::mdl::frequency_modes` | bins over both grounds, `u64` keys |
//! | `palette::Walk` (claim, spread) | `color::mdl::Walk` | [`Ink2::dist`] |
//! | `palette::blend_pairs_cached` | `color::blend_pairs_cached` | six coordinates ([`six`]) |
//! | `palette::straddle` | `color::mdl::straddle` | six coordinates |
//! | `palette::BlendEvidence` | `color::mdl::BlendEvidence` | the translucent-interior rule |
//! | `palette::refine_to_members` | `color::mdl::refine_to_members` | means over both grounds |
//! | [`mixture`] | [`crate::regions::mixture`] | `N` channels |
//! | [`absorb_blend_slivers`] | [`crate::regions::absorb_blend_slivers`] | `[W, a]`; [`CLEAR`] for the white backdrop |
//! | [`reassign_blend_pixels`] | [`crate::regions::reassign_blend_pixels`] | `[W, a]`; [`CLEAR`] for the white backdrop |
//!
//! They are deliberately not merged into generic code. The classic functions are the
//! shipped default and are held byte-identical by the gate; making them generic over
//! channel count and distance would put every opaque trace at the mercy of a change made
//! for transparency, and would cost the opaque path the two-ground conversions it does not
//! need. Keeping the fork means a change here cannot move an opaque result. The price is
//! that a fix to one side has to be considered for the other; the table above is the list
//! to check. Only the colour-free helpers are shared: the label-graph ones (connected
//! components and contact counts) from [`crate::regions`], and the distinct-colour index
//! and claimed-set tests (`color::distinct`), which read colour ids, not colours.

use rayon::prelude::*;

use crate::color::distinct::ColourIds;
use crate::color::{
    self, de00, linear_to_srgb, oklab_to_rgb, rgb_to_oklab, srgb_to_linear, Oklab, Palette,
    PaletteEvidence,
};
use crate::front_end::{self, Faces};
use crate::regions::{tally_contacts, SliverRound};
use crate::{gradient, regularize, ColorOptions, ColorTrace, Rgba, Stopwatch};

mod fade;
mod palette;
use fade::merge_fades;
pub use fade::Fade;
#[cfg(test)]
use fade::{alpha_params, fade_chi2, fit_colour_stops, fit_opacity, solve};
#[cfg(test)]
use palette::{claim_spread, interior_fraction, straddle_fraction};

/// Alpha at or above which a pixel or an ink is opaque.
pub const OPAQUE: f32 = 0.999;

/// Opacity below which a palette candidate that is not a blend has to show an interior to
/// be kept as an ink (the translucent-interior rule of `palette::BlendEvidence::measure`).
///
/// The rule asks every opacity it does not round to 1, so that the 0.95-0.99 rim just
/// inside an opaque silhouette is questioned (see the reference copy in
/// `reference_tests.rs`). A stroke narrower than about 1.5 px never reaches 1 either: box
/// filtering peaks at 0.990 on the 1.2 px bar of `bench/cases` `glyph_ring_bar`, and with
/// no interior to show, the ink was rejected and the glyph traced from its 0.28 fringe with
/// both counters lost. From 0.98 up a candidate is treated as opaque. On all 1386 icons of
/// `bench/alpha_eval.py` (128ss), 18 traces change, 11 better and 7 worse, and the three
/// means are unchanged to six places.
pub(crate) const TRANSLUCENT_BELOW: f32 = 0.98;

/// A colour seen over both grounds: `w` over white, `k` over the second ground
/// ([`SECOND_GROUND`]), in OKLab. For an opaque colour the two are the same point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ink2 {
    /// Over white.
    pub w: Oklab,
    /// Over the second ground (historically black, now [`SECOND_GROUND`]).
    pub k: Oklab,
}

impl Ink2 {
    /// An opaque colour: the same point over either ground.
    pub fn opaque(w: Oklab) -> Self {
        Ink2 { w, k: w }
    }

    /// The larger of the two grounds' OKLab distances. Plain OKLab distance when both
    /// colours are opaque.
    ///
    /// The maximum, not a sum or a mean, because the question is "can the two be told
    /// apart over *some* ground": white paint and the clear ground are identical over
    /// white and far apart over grey, and the distance must say they differ.
    #[inline]
    pub fn dist(self, o: Ink2) -> f32 {
        self.w.dist(o.w).max(self.k.dist(o.k))
    }

    /// CIEDE2000 over whichever ground tells the two apart better.
    pub fn de00(self, o: Ink2) -> f32 {
        de00(oklab_to_rgb(self.w), oklab_to_rgb(o.w))
            .max(de00(oklab_to_rgb(self.k), oklab_to_rgb(o.k)))
    }

    /// The opacity the two grounds imply: over white and over the second ground differ by
    /// `(1 - a)(1 - g)`.
    ///
    /// Solved per channel and averaged: `a = 1 − mean_c(W_c − K_c) / (1 − g)`, with `W`,
    /// `K` converted back to sRGB `[0, 1]`, then [`snap_alpha`]. Exact for a colour built
    /// by [`over_black`] unless that clamped a channel at 0.
    pub fn alpha(self) -> f32 {
        let (w, k) = (oklab_to_rgb(self.w), oklab_to_rgb(self.k));
        let d = ((w[0] - k[0]) + (w[1] - k[1]) + (w[2] - k[2])) / 3.0;
        snap_alpha(1.0 - d / (1.0 - second_ground()))
    }
}

/// The second ground colours are compared over, as a grey level. Black separates white
/// paint from the clear ground as well as anything can, but OKLab's lightness is a cube
/// root and near black it is stretched: a 2 % fringe over black sits 0.12 from black, three
/// merge radii, and every faint anti-aliased pixel read as an ink of its own. Mid-grey still
/// puts white paint (white) and the ground (grey) far apart, and a faint fringe next to the
/// ground where it belongs. (It was `INKVEC_NATIVE_GROUND`; nothing set it.)
pub const SECOND_GROUND: f32 = 0.5;

/// [`SECOND_GROUND`].
pub fn second_ground() -> f32 {
    SECOND_GROUND
}

/// Opacity pinned to exactly 0 or 1 when it is within measurement of either.
///
/// Clamped to `[0, 1]` first; above 0.995 becomes 1 and below 0.005 becomes 0, which is
/// about one 8-bit level either side.
pub fn snap_alpha(a: f32) -> f32 {
    let a = a.clamp(0.0, 1.0);
    if a > 0.995 {
        1.0
    } else if a < 0.005 {
        0.0
    } else {
        a
    }
}

/// The colour over the second ground (see [`second_ground`]), from the colour over white
/// and the alpha: `W - (1 - a)(1 - g)`.
///
/// Derivation: a colour `s` at opacity `a` shows `s·a + (1 − a)·G` over a ground `G`, so
/// over white `W = s·a + (1 − a)` and over grey `g` it is `W − (1 − a)(1 − g)`. sRGB
/// `[0, 1]` in and out; `a` is clamped to `[0, 1]` and each channel floored at 0.
#[inline]
pub fn over_black(w: [f32; 3], a: f32) -> [f32; 3] {
    let m = (1.0 - a.clamp(0.0, 1.0)) * (1.0 - second_ground());
    [
        (w[0] - m).max(0.0),
        (w[1] - m).max(0.0),
        (w[2] - m).max(0.0),
    ]
}

/// Every pixel as a two-ground point.
///
/// `rgb` is the image composited onto white (sRGB `[0, 1]`), `alpha` the source alpha.
/// Opaque pixels (`a ≥ OPAQUE`) skip the second conversion and get `k = w`.
pub fn pixel_points(rgb: &[[f32; 3]], alpha: &[f32]) -> Vec<Ink2> {
    rgb.par_iter()
        .zip(alpha.par_iter())
        .map(|(&c, &a)| {
            let w = rgb_to_oklab(c);
            if a >= OPAQUE {
                Ink2::opaque(w)
            } else {
                Ink2 {
                    w,
                    k: rgb_to_oklab(over_black(c, a)),
                }
            }
        })
        .collect()
}

/// Every palette entry as a two-ground point, from its colour over white and its opacity
/// (1 when the palette has no opacity for it).
pub fn ink_points(pal: &Palette) -> Vec<Ink2> {
    (0..pal.len())
        .map(|i| {
            let w = pal.colors[i];
            let a = pal.alpha.get(i).copied().unwrap_or(1.0);
            if a >= OPAQUE {
                Ink2::opaque(w)
            } else {
                Ink2 {
                    w,
                    k: rgb_to_oklab(over_black(pal.rgb[i], a)),
                }
            }
        })
        .collect()
}

/// Each pixel as `[W, a]`, the four channels every linear stage works in.
///
/// `W` is sRGB `[0, 1]` over white, `a` the alpha clamped to `[0, 1]`.
pub fn rgba_w(rgb: &[[f32; 3]], alpha: &[f32]) -> Vec<[f32; 4]> {
    rgb.iter()
        .zip(alpha)
        .map(|(c, &a)| [c[0], c[1], c[2], a.clamp(0.0, 1.0)])
        .collect()
}

/// Each palette entry as `[W, a]` (opacity 1 when the palette has none for it).
pub fn ink_rgba_w(pal: &Palette) -> Vec<[f32; 4]> {
    (0..pal.len())
        .map(|i| {
            let c = pal.rgb[i];
            [c[0], c[1], c[2], pal.alpha.get(i).copied().unwrap_or(1.0)]
        })
        .collect()
}

// ---------------------------------------------------------------------------------------
// Palette
// ---------------------------------------------------------------------------------------

/// Bins per OKLab axis, as in the classic palette.
const BINS: usize = 24;

/// A colour's OKLab bin, `L_i · 24² + a_i · 24 + b_i`, with the classic palette's ranges
/// (`L` over `[0, 1]`, `a` and `b` over `[−0.4, 0.4]`, clamped).
fn bin(c: Oklab) -> u64 {
    let li = ((c.l.clamp(0.0, 1.0) * (BINS - 1) as f32).round() as u64).min(BINS as u64 - 1);
    let ai = (((c.a + 0.4) / 0.8).clamp(0.0, 1.0) * (BINS - 1) as f32).round() as u64;
    let bi = (((c.b + 0.4) / 0.8).clamp(0.0, 1.0) * (BINS - 1) as f32).round() as u64;
    li * (BINS * BINS) as u64 + ai * BINS as u64 + bi
}

/// A two-ground point's six blend coordinates: the colour over white and over the second
/// ground ([`SECOND_GROUND`], mid-grey), in linear light or in sRGB.
///
/// `[W_r, W_g, W_b, K_r, K_g, K_b]`. Both halves are affine in `(P, a)`, so a coverage
/// blend of two inks is a straight segment in these six numbers, which is what the chord
/// tests need.
fn six(c: Ink2, linear: bool) -> [f32; 6] {
    let (w, k) = (oklab_to_rgb(c.w), oklab_to_rgb(c.k));
    let f = |v: f32| if linear { srgb_to_linear(v) } else { v };
    [f(w[0]), f(w[1]), f(w[2]), f(k[0]), f(k[1]), f(k[2])]
}

/// The inverse of [`six`]: clamp each coordinate to `[0, 1]`, encode if `linear`, and
/// convert both halves back to OKLab.
fn from_six(q: [f32; 6], linear: bool) -> Ink2 {
    let f = |v: f32| {
        let v = v.clamp(0.0, 1.0);
        if linear {
            linear_to_srgb(v)
        } else {
            v
        }
    };
    Ink2 {
        w: rgb_to_oklab([f(q[0]), f(q[1]), f(q[2])]),
        k: rgb_to_oklab([f(q[3]), f(q[4]), f(q[5])]),
    }
}

/// [`color`]'s blend test in six dimensions: `c` lies on the chord between two accepted
/// inks over white *and* over grey. An anti-aliased rim between an ink and the clear ground
/// is on such a chord (flat over white for a white ink, a ramp to grey over grey).
///
/// Same formula as the classic `blend_pairs` with `p`, `A`, `B` the [`six`] coordinates:
/// `t = ((p − A) · (B − A)) / |B − A|²` kept for `tmin ≤ t ≤ 1 − tmin`, and the residual
/// `off = Ink2::dist(c, from_six(A + t (B − A)))`, kept when `off ≤ tol`. Returns
/// `(i, j, linear, off)`, linear-light pairs first. The walk calls
/// `palette::blend_pairs_cached` with the inks' coordinates converted once.
#[cfg(test)]
fn blend_pairs(c: Ink2, accepted: &[Ink2], tol: f32, tmin: f32) -> Vec<(usize, usize, bool, f32)> {
    palette::blend_pairs_cached(c, &palette::InkSix::of(accepted), tol, tmin)
}

/// [`color::extract_palette_mdl`], with every colour a two-ground point: the same
/// frequency-ranked mode seeking, perceptual same-ink floor, merge radius,
/// description-length escape and its interior rule, representation test for rare
/// candidates (`color::represent`, with the clear ground always among the inks a pixel may
/// be a mixture of) and blend tests, asked over white and over grey at once.
///
/// The clear ground comes out as an ink of its own -- white over white, grey over grey,
/// opacity 0 -- and a translucent wash as one with its own opacity, with no alpha splitting
/// after the fact. `Palette::colors`/`rgb` hold each ink over white; `alpha` its opacity.
///
/// Differences from the classic walk, beyond the distance:
///
/// * the clear ink (opacity ≤ [`CLEAR_INK_ALPHA`]) does not count against `max_colors`;
///   once the cap is full the scan continues only to find it, and stops once it is found;
/// * nor does it use up the rarity exemption: the first ink that draws something is never
///   rare, as the first ink is not, so a lone small shape on a clear canvas is an ink
///   without having to be represented (see `palette::rarity_exempt`);
/// * a translucent candidate that is not a blend must have an interior (see
///   `palette::BlendEvidence::measure`);
/// * there is no `INKVEC_MERGE_DE00` experiment and the same-ink floor does not print.
///
/// `rgb` is sRGB `[0, 1]` composited onto white and `alpha` the source alpha, both
/// row-major `width × height`. At least one ink is always returned.
#[allow(clippy::too_many_arguments)]
pub fn extract_palette(
    rgb: &[[f32; 3]],
    alpha: &[f32],
    width: usize,
    height: usize,
    merge_distance: f32,
    max_colors: usize,
    ev: PaletteEvidence,
) -> Palette {
    let ids = ColourIds::of_rgba(rgb, alpha);
    extract_palette_ids(
        rgb,
        alpha,
        &ids,
        width,
        height,
        merge_distance,
        max_colors,
        ev,
    )
}

/// [`extract_palette`] with the image's (colour, opacity) ids already numbered
/// ([`ColourIds::of_rgba`]), so the caller can share them with the labelling.
#[allow(clippy::too_many_arguments)]
fn extract_palette_ids(
    rgb: &[[f32; 3]],
    alpha: &[f32],
    ids: &ColourIds,
    width: usize,
    height: usize,
    merge_distance: f32,
    max_colors: usize,
    ev: PaletteEvidence,
) -> Palette {
    let view = palette::NativeView::new(rgb, alpha, ids, width, height);
    palette::extract(&view, merge_distance, max_colors, ev)
}

/// The perceptual floor in two grounds: is `c` within `same_ink_de00` ([`Ink2::de00`]) of
/// the accepted ink nearest to it by [`Ink2::dist`]? False when nothing is accepted yet.
fn same_ink_as_accepted(c: Ink2, colors: &[Ink2], same_ink_de00: f32) -> bool {
    colors
        .iter()
        .min_by(|&&p, &&q| {
            p.dist(c)
                .partial_cmp(&q.dist(c))
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .is_some_and(|&near_ink| c.de00(near_ink) < same_ink_de00)
}

/// Every pixel to its nearest ink, over both grounds.
///
/// The two-ground [`color::label_image`]: nearest by [`Ink2::dist`], ties to the lower
/// index; label 0 for an empty palette. Found once per distinct (colour, opacity) point.
pub fn label_image(rgb: &[[f32; 3]], alpha: &[f32], pal: &Palette) -> Vec<u16> {
    palette::label(rgb, alpha, &ColourIds::of_rgba(rgb, alpha), pal)
}

// ---------------------------------------------------------------------------------------
// Blend absorption, in four channels
// ---------------------------------------------------------------------------------------

/// The clear ground, as `[W, a]`.
pub const CLEAR: [f32; 4] = [1.0, 1.0, 1.0, 0.0];

/// Opacity at or below which an ink is the clear ground, not a colour (for the colour cap).
pub const CLEAR_INK_ALPHA: f32 = 0.02;

/// Squared Euclidean distance in `N` channels.
fn d2<const N: usize>(a: [f32; N], b: [f32; N]) -> f32 {
    let mut s = 0.0;
    for k in 0..N {
        let e = a[k] - b[k];
        s += e * e;
    }
    s
}

/// [`crate::regions::mixture`] in `N` channels: `c` as the nearest convex mixture of two or
/// three of `cols`, returning the residual and the dominant one.
///
/// The same computation in `N` dimensions: segments by clamped projection, triangles by the
/// 2x2 normal equations with only interior solutions offered, dominant ink by largest
/// weight, first candidate winning ties. With `[W, a]` (`N = 4`) the residual is a
/// Euclidean distance over colour-over-white and alpha, both in `[0, 1]`. `None` with
/// fewer than two inks or when all pairs and triples are degenerate.
pub fn mixture<const N: usize>(c: [f32; N], cols: &[[f32; N]]) -> Option<(f32, usize)> {
    let k = cols.len();
    if k < 2 {
        return None;
    }
    let dot = |a: &[f32; N], b: &[f32; N]| -> f32 {
        let mut s = 0.0;
        for i in 0..N {
            s += a[i] * b[i];
        }
        s
    };
    let sub = |a: [f32; N], b: [f32; N]| -> [f32; N] {
        let mut r = [0.0; N];
        for i in 0..N {
            r[i] = a[i] - b[i];
        }
        r
    };
    let mut best: Option<(f32, usize)> = None;
    let mut offer = |r2: f32, who: usize| {
        if best.is_none_or(|(b, _)| r2 < b) {
            best = Some((r2, who));
        }
    };
    for i in 0..k {
        for j in i + 1..k {
            let (a, b) = (cols[i], cols[j]);
            let u = sub(b, a);
            let uu = dot(&u, &u);
            if uu < 1e-12 {
                continue;
            }
            let t = (dot(&sub(c, a), &u) / uu).clamp(0.0, 1.0);
            let mut q = a;
            for m in 0..N {
                q[m] += u[m] * t;
            }
            offer(d2(c, q), if t < 0.5 { i } else { j });
        }
    }
    for i in 0..k {
        for j in i + 1..k {
            for m in j + 1..k {
                let (a, b, e) = (cols[i], cols[j], cols[m]);
                let (u, v, w) = (sub(b, a), sub(e, a), sub(c, a));
                let (uu, vv, uv) = (dot(&u, &u), dot(&v, &v), dot(&u, &v));
                let det = uu * vv - uv * uv;
                if det.abs() < 1e-12 {
                    continue;
                }
                let (wu, wv) = (dot(&w, &u), dot(&w, &v));
                let sc = (vv * wu - uv * wv) / det;
                let tc = (uu * wv - uv * wu) / det;
                if sc < 0.0 || tc < 0.0 || sc + tc > 1.0 {
                    continue;
                }
                let mut q = a;
                for z in 0..N {
                    q[z] += u[z] * sc + v[z] * tc;
                }
                let wa = 1.0 - sc - tc;
                let who = if wa >= sc && wa >= tc {
                    i
                } else if sc >= tc {
                    j
                } else {
                    m
                };
                offer(d2(c, q), who);
            }
        }
    }
    best.map(|(r2, who)| (r2.sqrt(), who))
}

/// [`crate::regions::absorb_blend_slivers`] in four channels. The white backdrop becomes
/// the clear ink, which is what a partly transparent pixel is partly made of.
///
/// `px` and `inks` are `[W, a]` ([`rgba_w`], [`ink_rgba_w`]); `labels` is edited in place.
/// Same tests, tolerance `max(3 σ_noise, 0.025)` and two rounds as the classic version
/// (see [`crate::regions::absorb_blend_slivers`] for the reasoning). The differences:
/// [`CLEAR`] joins the candidate inks when a pixel of the sliver is translucent
/// (`a < 0.99`) and no candidate is already clear (`a < 0.005`), and there are no debug
/// prints. Returns the number of components absorbed.
pub fn absorb_blend_slivers(
    labels: &mut [u16],
    px: &[[f32; 4]],
    w: usize,
    h: usize,
    inks: &[[f32; 4]],
    sigma_noise: f64,
) -> usize {
    let tol = (3.0 * sigma_noise).max(0.025) as f32;
    let mut absorbed = 0usize;
    for _round in 0..2 {
        let round = SliverRound::of(labels, w, h);
        let mut changed = 0usize;
        let n_labels = labels
            .iter()
            .copied()
            .max()
            .map_or(1, |m| m as usize + 1)
            .max(inks.len());
        let mut contacts: Vec<usize> = vec![0; n_labels];
        for group in (0..round.comps.len()).filter_map(|id| round.thin(id)) {
            let comp = &round.comps.comp;
            if absorb_sliver(group, comp, labels, px, w, h, inks, tol, &mut contacts) {
                changed += 1;
            }
        }
        absorbed += changed;
        if changed == 0 {
            break;
        }
    }
    absorbed
}

/// Try to dissolve one component in four channels; returns whether it was absorbed.
///
/// The thin / few-inks / blend tests of `regions::absorb_sliver`, with [`CLEAR`] as the
/// backdrop pseudo-ink. On success each pixel moves to the dominant ink of its nearest
/// [`mixture`]; when the clear ink dominates, to the dominant real ink (or the most-touched
/// neighbour if no mixture of the real inks exists).
#[allow(clippy::too_many_arguments)]
fn absorb_sliver(
    group: &[usize],
    comp: &[u32],
    labels: &mut [u16],
    px: &[[f32; 4]],
    w: usize,
    h: usize,
    inks: &[[f32; 4]],
    tol: f32,
    contacts: &mut [usize],
) -> bool {
    let area = group.len();
    if area == 0 {
        return false;
    }
    let id = comp[group[0]];
    let (interior, foreign) = tally_contacts(group, id, comp, labels, w, h, contacts);
    if interior * 5 >= area || foreign == 0 {
        return false;
    }
    let mut tally: Vec<(usize, u16)> = contacts
        .iter()
        .enumerate()
        .filter(|(_, &c)| c > 0)
        .map(|(l, &c)| (c, l as u16))
        .collect();
    tally.sort_by_key(|&(c, l)| (std::cmp::Reverse(c), l));
    tally.truncate(3);
    let covered: usize = tally.iter().map(|&(c, _)| c).sum();
    if covered * 5 < foreign * 4 {
        return false;
    }
    let mut labs: Vec<Option<u16>> = tally.iter().map(|&(_, l)| Some(l)).collect();
    let mut cols: Vec<[f32; 4]> = Vec::with_capacity(4);
    for &(_, l) in &tally {
        let Some(&c) = inks.get(l as usize) else {
            continue;
        };
        cols.push(c);
    }
    if cols.len() != labs.len() || cols.len() < 2 {
        return false;
    }
    if group.iter().any(|&p| px[p][3] < 0.99) && !cols.iter().any(|c| c[3] < 0.005) {
        cols.push(CLEAR);
        labs.push(None);
    }
    let mut pass = 0usize;
    let mut dest: Vec<u16> = Vec::with_capacity(area);
    for &p in group {
        let Some((r, who)) = mixture(px[p], &cols) else {
            dest.push(labels[p]);
            continue;
        };
        if r <= tol {
            pass += 1;
        }
        dest.push(match labs[who] {
            Some(l) => l,
            None => match mixture(px[p], &cols[..labs.len() - 1]) {
                Some((_, w2)) => labs[w2]
                    .expect("only the clear entry is None, and it is last, outside the slice"),
                None => tally[0].1,
            },
        });
    }
    if pass * 5 < area * 4 {
        return false;
    }
    for (&p, &l) in group.iter().zip(&dest) {
        labels[p] = l;
    }
    true
}

/// [`crate::regions::reassign_blend_pixels`] in four channels.
///
/// Same rule (move a pixel to the dominant ink of its nearest [`mixture`] of its own and
/// up to three neighbouring inks when the residual is within `max(3 σ_noise, 0.025)` and
/// below half its distance to its own ink; up to four snapshot rounds, run by
/// [`crate::regions::relabel_rounds`]), with `[W, a]`
/// pixels and inks and [`CLEAR`] as the backdrop pseudo-ink. Returns the number of moves.
pub fn reassign_blend_pixels(
    labels: &mut [u16],
    px: &[[f32; 4]],
    w: usize,
    h: usize,
    inks: &[[f32; 4]],
    sigma_noise: f64,
) -> usize {
    const ROUNDS: usize = 4;
    let tol = (3.0 * sigma_noise).max(0.025) as f32;
    let decide = |snap: &[u16], p: usize| -> Option<u16> {
        let (x, y) = (p % w, p / w);
        let own = snap[p];
        let mut labs = [own; 4];
        let mut nl = 1usize;
        for (dx, dy) in [
            (-1i32, -1i32),
            (0, -1),
            (1, -1),
            (-1, 0),
            (1, 0),
            (-1, 1),
            (0, 1),
            (1, 1),
        ] {
            let (qx, qy) = (x as i32 + dx, y as i32 + dy);
            if qx < 0 || qy < 0 || qx >= w as i32 || qy >= h as i32 {
                continue;
            }
            let l = snap[qy as usize * w + qx as usize];
            if !labs[..nl].contains(&l) && nl < 4 {
                labs[nl] = l;
                nl += 1;
            }
        }
        if nl < 2 {
            return None;
        }
        let c = px[p];
        let oc = *inks.get(own as usize)?;
        let resid_own = d2(c, oc).sqrt();
        let mut cols: Vec<[f32; 4]> = Vec::with_capacity(5);
        let mut keep: Vec<Option<u16>> = Vec::with_capacity(5);
        for &l in &labs[..nl] {
            if let Some(&cc) = inks.get(l as usize) {
                cols.push(cc);
                keep.push(Some(l));
            }
        }
        if c[3] < 0.99 && !cols.iter().any(|q| q[3] < 0.005) {
            cols.push(CLEAR);
            keep.push(None);
        }
        let (r, who) = mixture(c, &cols)?;
        let target = match keep[who] {
            Some(l) => l,
            None => match mixture(c, &cols[..cols.len() - 1]) {
                Some((_, w2)) => keep[w2]
                    .expect("only the clear entry is None, and it is last, outside the slice"),
                None => return None,
            },
        };
        (target != own && r <= tol && r < 0.5 * resid_own).then_some(target)
    };
    crate::regions::relabel_rounds(labels, w, h, ROUNDS, decide)
}

// ---------------------------------------------------------------------------------------
// The colour path
// ---------------------------------------------------------------------------------------

/// Two palette entries may be merged into one gradient only when they are drawn at the
/// same opacity: a fill here is fitted over white, where the clear ground and white paint
/// are the same colour.
///
/// Returns the gate handed to `merge_gradient_bands_guarded`: true when the two entries'
/// opacities differ by less than 0.05 (a missing opacity counts as 1). No classic mirror;
/// on the opaque path every ink has opacity 1 and the gate would always pass.
pub fn same_opacity(pal: &Palette) -> impl Fn(u16, u16) -> bool + Sync + '_ {
    move |a: u16, b: u16| {
        let fa = pal.alpha.get(a as usize).copied().unwrap_or(1.0);
        let fb = pal.alpha.get(b as usize).copied().unwrap_or(1.0);
        (fa - fb).abs() < 0.05
    }
}

/// Mean opacity at or above which a feature the carve stage cut out is paint
/// ([`name_carved_paint`]): most of its coverage is drawn.
///
/// Measured 2026-10-02 on every feature the carve named by the clear ink in the screen
/// and held_a icons at 128 px: anti-aliasing residue left in the clear ground's interior
/// (light grey flecks in `simple-icons/mysql`, pale blue in `twemoji/1faa3`) reads 0.14 to
/// 0.36, and painting those opaque cost dE00 on five of the eight icons; paint reads 1.00
/// (white details in two openmoji icons) and the repro's pale disc, rim and all, 0.80 to
/// 0.92. The half sits between the two groups.
const CARVED_PAINT_ALPHA: f32 = 0.5;

/// Name each feature the carve stage minted by an ink that draws something, when the carve
/// named it by the clear ground although its own pixels are paint, and by the clear ground
/// when it is the other way round.
///
/// The carve (`gradient::carve_residual_features_with_detail_noise`) is shared with the
/// classic path and names a minted feature by the palette entry nearest its median colour
/// over white (squared sRGB distance). Over white the clear ground *is* white, so a light
/// feature -- pale yellow, white paint -- is named by the clear ink whenever no light paint
/// ink is nearer, and on this path a face's opacity is its ink's: the feature was cut out
/// as a face and then drawn at opacity 0. The 2026-10-02 repro: a 30 px² pale-yellow disc
/// beside a black disc on a clear 128 px canvas (too rare to be an ink itself then, see
/// `palette::rarity_exempt`; since `color::represent` a rare shape that clears the
/// representation floor is an ink, and this naming covers what stays under it) was traced
/// to nothing.
///
/// For each minted label `l` (`from..label_ink.len()`) whose ink is clear (opacity ≤
/// [`CLEAR_INK_ALPHA`]): take the feature's mean colour over white `W̄` and mean opacity `ā`
/// over its pixels. When `ā ≥` [`CARVED_PAINT_ALPHA`] the feature is paint, and the label
/// is renamed to the visible ink nearest the two-ground point of `(W̄, ā)` by
/// [`Ink2::dist`], ties to the lower index. A feature named by an opaque ink with `ā` below
/// that is a gap: it is renamed to the clear ink. Its rim, half paint, can make its median
/// colour nearer a light paint than white, and it was then painted over (the gap between the
/// hair and the sleeve of `noto-emoji/emoji_u1f481_1f3fc` at 128 px, 13 px with 4 of them
/// quite clear). Every other feature keeps its name, so a trace with neither is unchanged in
/// every byte. Its fill (the feature's own median colour) is not touched.
///
/// Cost: one O(w·h) pass summing the features, and only when a minted label is named by the
/// clear ink or an opaque one; nothing at all without a visible ink. Edge cases: `from` past the end (the
/// carve minted nothing) and an out-of-range ink index (treated as clear) are no-ops.
///
/// Not from the literature: a naming rule for this pipeline's carve stage, because the
/// carve's over-white comparison cannot tell white paint from the clear ground, which is
/// the distinction this module exists to keep (two grounds, see the module docs). See also:
/// the classic carve in `gradient/carve.rs`, which keeps its sRGB naming, since on an
/// opaque image every ink is paint.
///
/// Returns the features that are paint in part and a gap in part: named by an opaque ink,
/// `ā` not below [`CARVED_PAINT_ALPHA`], and at least [`CARVED_GAP`] pixels that are
/// ([`cut_carved_gaps`]).
fn name_carved_paint(
    labels: &[u16],
    rgb: &[[f32; 3]],
    alpha: &[f32],
    pal: &Palette,
    label_ink: &mut [usize],
    from: usize,
) -> Vec<(usize, f32)> {
    let clear = |i: usize| pal.alpha.get(i).is_none_or(|&a| a <= CLEAR_INK_ALPHA);
    let opaque = |i: usize| pal.alpha.get(i).is_some_and(|&a| a >= 1.0);
    let ground = (0..pal.len()).find(|&i| clear(i));
    let renamed: Vec<usize> = (from..label_ink.len())
        .filter(|&l| clear(label_ink[l]) || (ground.is_some() && opaque(label_ink[l])))
        .collect();
    let visible: Vec<usize> = (0..pal.len()).filter(|&i| !clear(i)).collect();
    if renamed.is_empty() || visible.is_empty() {
        return Vec::new();
    }
    let mut mixed = Vec::new();
    // Per renamed label: Σ colour over white, Σ opacity, pixel count, pixels of a gap.
    // `slot[l - from]` is the label's row in `sums`, or `usize::MAX` when it is not being
    // renamed.
    let mut slot = vec![usize::MAX; label_ink.len() - from];
    for (k, &l) in renamed.iter().enumerate() {
        slot[l - from] = k;
    }
    let mut sums = vec![([0.0f64; 3], 0.0f64, 0usize, 0usize); renamed.len()];
    for (p, &l) in labels.iter().enumerate() {
        let l = l as usize;
        if l < from || l >= label_ink.len() || slot[l - from] == usize::MAX {
            continue;
        }
        let s = &mut sums[slot[l - from]];
        for c in 0..3 {
            s.0[c] += rgb[p][c] as f64;
        }
        s.1 += alpha[p] as f64;
        s.2 += 1;
        s.3 += usize::from(alpha[p] < CARVED_PAINT_ALPHA);
    }
    let inks = ink_points(pal);
    for (k, &l) in renamed.iter().enumerate() {
        let (sum_w, sum_a, n, gap) = sums[k];
        if n == 0 {
            continue;
        }
        let a_mean = (sum_a / n as f64) as f32;
        let named_clear = clear(label_ink[l]);
        if (a_mean < CARVED_PAINT_ALPHA) == named_clear {
            if !named_clear && ground.is_some() && gap >= CARVED_GAP {
                mixed.push((l, gap as f32 / n as f32));
            }
            continue;
        }
        if let (false, Some(ground)) = (named_clear, ground) {
            label_ink[l] = ground;
            continue;
        }
        let w_mean = sum_w.map(|v| (v / n as f64) as f32);
        let point = pixel_points(&[w_mean], &[a_mean])[0];
        // `visible` is non-empty, so there is a nearest; ties keep the lower index.
        let mut best = visible[0];
        let mut best_d = point.dist(inks[best]);
        for &i in &visible[1..] {
            let d = point.dist(inks[i]);
            if d < best_d {
                best = i;
                best_d = d;
            }
        }
        label_ink[l] = best;
    }
    mixed
}

/// Fewest pixels of a gap worth cutting out of a carved feature: the fewest the carve mints
/// a feature from.
const CARVED_GAP: usize = 4;

/// Cut the gap out of each carved feature that is paint in part ([`name_carved_paint`]'s
/// result): its quite opaque pixels keep the label, with their own median colour, and the
/// others go to the clear ground.
///
/// The carve takes every connected pixel its region's fill does not explain, over white. A
/// highlight and the clear gap beside it are then one feature, with a colour of neither: the
/// gap between the hair and the sleeve of `noto-emoji/emoji_u1f481_1f3fc` at 128 px was
/// painted a pale blond.
fn cut_carved_gaps(
    labels: &mut [u16],
    rgb: &[[f32; 3]],
    alpha: &[f32],
    pal: &Palette,
    label_ink: &[usize],
    fills: &mut [gradient::FillFit],
    mixed: &[usize],
) {
    let clear = |&i: &usize| pal.alpha[i] <= CLEAR_INK_ALPHA && label_ink.get(i) == Some(&i);
    let Some(ground) = (0..pal.alpha.len()).find(clear) else {
        return;
    };
    for &l in mixed {
        let (paint, gap): (Vec<usize>, Vec<usize>) = (0..labels.len())
            .filter(|&p| labels[p] as usize == l)
            .partition(|&p| snap_alpha(alpha[p]) == 1.0);
        for p in gap {
            labels[p] = ground as u16;
        }
        if !paint.is_empty() {
            fills[l].model = gradient::FillModel::Flat(gradient::carve::median_colour(rgb, &paint));
        }
    }
}

/// Share of a thin face's pixels that must read as coverage of its ink for the face to be
/// painted that ink ([`paint_thin_faces_their_ink`]).
const THIN_COVERAGE_SHARE: f32 = 0.9;

/// Paint each flat face of an opaque ink that owns no interior pixel its ink's colour, when
/// its pixels are that ink partly covering the clear ground. Returns how many changed.
///
/// A face with no interior pixel is all boundary: every pixel it owns is partly covered. Its
/// fill, fitted over white from those pixels, is then the ink mixed with whatever shares
/// them, and against the clear ground that is white: a 1 px line of `#204080` between two
/// rows fitted as `#7488b0`, and the boundary solve, honest about that colour, widened the
/// line to 1.6 px to darken the image enough. The palette ink is the better estimate of
/// such a face's colour, and with it the solve places the edges by coverage.
///
/// The evidence is per pixel: over white a pixel of ink `k` at coverage `a` reads
/// `1 + a·(k − 1)` (the image is composited over white in sRGB), and its alpha is `a`. When
/// at least [`THIN_COVERAGE_SHARE`] of the face's pixels read so, within four 8-bit levels
/// per channel, the face is the ink's coverage. An opaque tint of the ink lies on the same
/// line from the ink to white but at full opacity, and a thin face between two opaque
/// colours is a blend of those, not of the ground; both are left as fitted. Faces of a
/// translucent ink keep their fill too, their opacity already accounting for the ground.
fn paint_thin_faces_their_ink(
    faces: &[u16],
    (w, h): (usize, usize),
    (rgb, alpha): (&[[f32; 3]], &[f32]),
    face_fill: &mut [gradient::FillFit],
    face_color: &[usize],
    pal: &Palette,
) -> usize {
    const TOL: f32 = 4.0 / 255.0;
    let n = face_fill.len().min(face_color.len());
    let interior = color::snap::interior_counts(faces, w, h, n);
    // The opaque ink of each candidate face: flat, no interior pixel, an opaque ink.
    let ink_of = |f: usize| -> Option<[f32; 3]> {
        let ink = face_color[f];
        let flat = matches!(face_fill[f].model, gradient::FillModel::Flat(_));
        let opaque = pal.alpha.get(ink).is_none_or(|&a| a >= OPAQUE);
        (flat && interior[f] == 0 && ink < pal.len() && opaque).then(|| pal.rgb[ink])
    };
    let inks: Vec<Option<[f32; 3]>> = (0..n).map(ink_of).collect();
    if inks.iter().all(Option::is_none) {
        return 0;
    }
    // Per candidate face: (pixels that read as coverage of its ink, pixels).
    let mut tally = vec![(0u32, 0u32); n];
    for ((&f, &c), &a) in faces.iter().zip(rgb).zip(alpha).take(w * h) {
        let Some(k) = inks.get(f as usize).copied().flatten() else {
            continue;
        };
        let fits = (0..3).all(|i| (c[i] - (1.0 + a * (k[i] - 1.0))).abs() <= TOL);
        let t = &mut tally[f as usize];
        t.0 += u32::from(fits);
        t.1 += 1;
    }
    let mut changed = 0;
    for f in 0..n {
        let (Some(k), (fits, count)) = (inks[f], tally[f]) else {
            continue;
        };
        let covered = count > 0 && fits as f32 >= THIN_COVERAGE_SHARE * count as f32;
        if covered && face_fill[f].model != gradient::FillModel::Flat(k) {
            face_fill[f].model = gradient::FillModel::Flat(k);
            changed += 1;
        }
    }
    changed
}

/// Share of the pixels well inside a face that must be solid for it to be solid.
const SOLID_SHARE: f32 = 0.9;

/// Give the flat faces that are solid a solid ink. Returns how many got one.
///
/// Every pixel is labelled with an ink the palette has, and the palette leaves out a colour
/// that is mostly found in blends: one with less than [`color::BLEND_INTERIOR_FRACTION`] of its
/// pixels inside an area of it. A small grey area among black outlines fails that, since every
/// outline has a rim of the same grey. Its pixels then go to the nearest ink there is, and
/// a half-clear one can be: in `openmoji/1F4DD` at 128 px, a single pixel of the pencil's rim
/// became an ink by claiming the grey beside it. The ferrule, solid `#d0cfce`, was painted
/// `#cecdcc` at 52 % opacity.
///
/// Here the face is known, so its inside answers it. In 1,652 pictures, 40 flat faces of a
/// see-through ink hold a solid pixel well inside them: 38 are solid throughout, and the other
/// two at 35 % and 0.1 %, so where the share is cut ([`SOLID_SHARE`]) hardly matters.
/// The fill is the median colour of the inside, and the ink an opaque one of that colour, added
/// to the palette if it has none.
fn give_solid_faces_solid_ink(
    faces: &[u16],
    (w, h): (usize, usize),
    (rgb, alpha): (&[[f32; 3]], &[f32]),
    face_fill: &mut [gradient::FillFit],
    face_color: &mut [usize],
    face_fade: &[Option<Fade>],
    pal: &mut Palette,
) -> usize {
    let n = face_fill.len().min(face_color.len());
    let see_through = |f: usize| {
        let a = pal.alpha.get(face_color[f]).copied().unwrap_or(1.0);
        let flat = matches!(face_fill[f].model, gradient::FillModel::Flat(_));
        a < TRANSLUCENT_BELOW && flat && face_fade.get(f).is_none_or(Option::is_none)
    };
    let wanted: Vec<bool> = (0..n).map(see_through).collect();
    if w < 3 || h < 3 || !wanted.contains(&true) {
        return 0;
    }
    // Per wanted face, the pixels well inside it: (how many, the solid ones).
    let mut inside: Vec<(usize, Vec<usize>)> = vec![(0, Vec::new()); n];
    for y in 1..h - 1 {
        for p in y * w + 1..(y + 1) * w - 1 {
            let f = faces[p];
            let whole = [p - 1, p + 1, p - w, p + w].iter().all(|&q| faces[q] == f);
            if whole && wanted.get(f as usize) == Some(&true) {
                let (all, solid) = &mut inside[f as usize];
                *all += 1;
                if alpha[p] >= OPAQUE {
                    solid.push(p);
                }
            }
        }
    }
    let mut changed = 0;
    for (f, (all, solid)) in inside.iter().enumerate() {
        if solid.is_empty() || (solid.len() as f32) < SOLID_SHARE * *all as f32 {
            continue;
        }
        let c = gradient::carve::median_colour(rgb, solid);
        let same = |i: &usize| {
            let near = (0..3).all(|k| (pal.rgb[*i][k] - c[k]).abs() <= 1.0 / 255.0);
            near && pal.alpha.get(*i).is_none_or(|&a| a >= TRANSLUCENT_BELOW)
        };
        face_color[f] = (0..pal.len()).find(same).unwrap_or_else(|| {
            pal.colors.push(rgb_to_oklab(c));
            pal.rgb.push(c);
            pal.weight.push(solid.len() as f32 / (w * h) as f32);
            pal.alpha.push(1.0);
            pal.len() - 1
        });
        face_fill[f].model = gradient::FillModel::Flat(c);
        changed += 1;
    }
    changed
}

/// Stage 9 of [`trace_color`]: the fill, ink and fade of every face, taken from the label it was
/// split from (`src`). Solid faces then get a solid ink ([`give_solid_faces_solid_ink`]), and
/// the fills are settled ([`settle_fills`]).
fn paint_faces(
    (faces, src): (&[u16], &[usize]),
    size: (usize, usize),
    pixels: (&[[f32; 3]], &[f32]),
    (fills, inks, fades): (&[gradient::FillFit], &[usize], &[Option<Fade>]),
    pal: &mut Palette,
) -> (Vec<gradient::FillFit>, Vec<usize>, Vec<Option<Fade>>) {
    let mut fill = front_end::face_fills(src, fills, pal, [1.0, 1.0, 1.0]);
    let mut ink = front_end::face_inks(src, inks);
    let fade: Vec<Option<Fade>> = (src.iter().map(|&l| fades.get(l).cloned().flatten())).collect();
    let solid = give_solid_faces_solid_ink(faces, size, pixels, &mut fill, &mut ink, &fade, pal);
    crate::diag!(
        "fills",
        "native alpha: solid faces given a solid ink: {solid}"
    );
    settle_fills(faces, size, pixels, &mut fill, &ink, &fade, pal);
    (fill, ink, fade)
}

/// The colour path with transparency carried natively. Mirrors
/// [`crate::trace_color_full_with_alpha`] stage for stage; see the module docs for what
/// changes and why.
///
/// `img` is the source (straight RGBA `[0, 1]`), `alpha` its alpha per pixel (the caller
/// has checked that some pixel is below [`OPAQUE`]). The stages, in order:
///
/// 1. **intake**: noise estimate on luminance, soft-intake test (edge width, lossy
///    container, ringing), exactly as the classic path;
/// 2. **palette**: [`extract_palette`] (two grounds);
/// 3. **labels**: [`label_image`], then on a soft intake the measured residual noise
///    raises `σ` (capped at [`color::MEASURED_SIGMA_CAP`]);
/// 4. **despeckle**: [`crate::despeckle`];
/// 5. **blend_absorb**: [`absorb_blend_slivers`] and [`reassign_blend_pixels`] in `[W, a]`,
///    then despeckle again if anything moved (skipped with `INKVEC_NO_ABSORB`);
/// 6. **merge_bands**: the classic gradient-band merge over white, gated by
///    [`same_opacity`] (only with `opts.gradients`);
/// 7. **carve**: the classic residual-feature carve (with `opts.gradients`, unless
///    `INKVEC_NO_CARVE`), then [`name_carved_paint`] so a feature of paint is never
///    named by the clear ink;
/// 8. **fades**: `merge_fades` joins translucent bands into opacity gradients (with
///    `opts.gradients`);
/// 9. **split**: [`crate::split_components`], then each face's fill, ink and fade
///    ([`paint_faces`]) and its rim's opacity;
/// 10. everything after the face map is shared: [`crate::finish_color_trace_alpha`] with
///     the source alpha and each face's opacity, and the fades attached to the result.
pub fn trace_color(img: &Rgba, opts: &ColorOptions, alpha: &[f32]) -> ColorTrace {
    let (w, h) = (img.width, img.height);
    let rgb = img.composited([1.0, 1.0, 1.0]);

    let sigma_noise = front_end::luminance_noise(&rgb, w, h);
    let min_region = opts.min_region;
    let mut sw = Stopwatch::start();
    inkvec_core::progress::begin("palette");
    let gates = front_end::IntakeGates::measure(&rgb, w, h, opts.lossy_intake);
    gates.report_native(w, h);
    let soft_intake = gates.soft_intake;

    let (mut pal, mut labels, sigma_noise) =
        palette_and_labels(&rgb, alpha, (w, h), opts, sigma_noise, &gates, &mut sw);
    sw.mark("labels");
    inkvec_core::progress::begin("despeckle");
    crate::despeckle(&mut labels, w, h, min_region);
    sw.mark("despeckle");
    inkvec_core::progress::begin("blend_absorb");
    if opts.absorb_blends && !inkvec_core::env::flag("INKVEC_NO_ABSORB") {
        absorb_blends(
            &mut labels,
            (&rgb, alpha),
            (w, h),
            &pal,
            sigma_noise,
            min_region,
        );
    }
    sw.mark("blend_absorb");
    inkvec_core::progress::begin("merge_bands");
    let stages = front_end::LabelStages::new(img, &rgb, &pal, sigma_noise, opts);
    let (mut fills_by_label, mut label_ink) =
        stages.merge_bands_guarded(&mut labels, Some(&same_opacity(&pal)));
    sw.mark("merge_bands");
    inkvec_core::progress::begin("carve");
    let carved_from = fills_by_label.len();
    stages.carve(&mut labels, &mut fills_by_label, &mut label_ink, None);
    // The merge cuts out what its gradients leave as well, and knows no opacity either. Its
    // other regions have a rim of half clear pixels, and no gap.
    let mixed = name_carved_paint(&labels, &rgb, alpha, &pal, &mut label_ink, pal.len());
    let fills = &mut fills_by_label;
    let flat = |l: usize| matches!(fills[l].model, gradient::FillModel::Flat(_));
    let holds = |&(l, share): &(usize, f32)| l >= carved_from || (flat(l) && share >= 0.25);
    let gaps: Vec<usize> = mixed.iter().filter(|m| holds(m)).map(|m| m.0).collect();
    cut_carved_gaps(&mut labels, &rgb, alpha, &pal, &label_ink, fills, &gaps);
    sw.mark("carve");
    inkvec_core::progress::begin("fades");
    let fade_of_label = if opts.gradients {
        merge_fades(
            &mut labels,
            &mut fills_by_label,
            &mut label_ink,
            &rgb,
            alpha,
            w,
            h,
            &pal,
            sigma_noise,
            gradient::bic_lambda(w * h),
        )
    } else {
        Vec::new()
    };
    sw.mark("fades");
    inkvec_core::progress::begin("split");
    let (labels, face_src) = crate::split_components(&labels, w, h);
    sw.mark("split");
    let (face_fill, face_color, face_fade) = paint_faces(
        (&labels, &face_src),
        (w, h),
        (&rgb, alpha),
        (&fills_by_label, &label_ink, &fade_of_label),
        &mut pal,
    );
    let face_alpha = rim_alpha(&labels, (w, h), &face_fade, &face_color, &pal);
    crate::finish_color_trace_alpha(
        img,
        opts,
        &rgb,
        pal,
        Faces {
            labels,
            fill: face_fill,
            color: face_color,
            alpha: Some(face_alpha),
            fade: face_fade,
        },
        sigma_noise,
        soft_intake,
        &mut sw,
        Some(alpha),
    )
}

/// Stages 2 and 3 of [`trace_color`]: the two-ground palette, then the nearest ink per
/// pixel, then on a soft intake the measured residual noise raises `σ`. Marks `palette` on
/// `sw` and opens `labels`; returns the palette, the labels and the noise level.
fn palette_and_labels(
    rgb: &[[f32; 3]],
    alpha: &[f32],
    (w, h): (usize, usize),
    opts: &ColorOptions,
    sigma_noise: f64,
    gates: &front_end::IntakeGates,
    sw: &mut Stopwatch,
) -> (Palette, Vec<u16>, f64) {
    let mut sigma_noise = sigma_noise;
    let ids = ColourIds::of_rgba(rgb, alpha);
    let pal = extract_palette_ids(
        rgb,
        alpha,
        &ids,
        w,
        h,
        opts.merge_distance,
        opts.max_colors,
        PaletteEvidence {
            sigma_noise,
            lambda: gradient::bic_lambda(w * h),
            noise_sigmas: gates.noise_sigmas,
            same_ink_de00: gates.same_ink_de00,
        },
    );
    sw.mark("palette");
    inkvec_core::progress::begin("labels");
    let labels = palette::label(rgb, alpha, &ids, &pal);
    drop(ids);
    if gates.soft_intake {
        let cap = color::MEASURED_SIGMA_CAP / 255.0;
        let measured = (regularize::residual_sigma(rgb, &labels, w, h, &pal)
            * color::MEASURED_SIGMA_SCALE)
            .min(cap);
        sigma_noise = sigma_noise.max(measured);
    }
    (pal, labels, sigma_noise)
}

/// Stage 5 of [`trace_color`], **blend_absorb**, in `[W, a]`: slivers and blend pixels go
/// back to the inks they are blends of, then despeckle again if anything moved.
fn absorb_blends(
    labels: &mut [u16],
    (rgb, alpha): (&[[f32; 3]], &[f32]),
    (w, h): (usize, usize),
    pal: &Palette,
    sigma_noise: f64,
    min_region: usize,
) {
    let px4 = rgba_w(rgb, alpha);
    let inks4 = ink_rgba_w(pal);
    let absorbed = absorb_blend_slivers(labels, &px4, w, h, &inks4, sigma_noise);
    let moved = reassign_blend_pixels(labels, &px4, w, h, &inks4, sigma_noise);
    if absorbed > 0 || moved > 0 {
        crate::despeckle(labels, w, h, min_region);
    }
}

/// The face fills of [`trace_color`] settled before the geometry: one artist ink, one hex
/// (`color::snap`), over white, as every fill here is fitted (a fade's fill is its colour
/// profile and keeps it); then thin faces painted their ink
/// ([`paint_thin_faces_their_ink`]).
fn settle_fills(
    labels: &[u16],
    (w, h): (usize, usize),
    (rgb, alpha): (&[[f32; 3]], &[f32]),
    face_fill: &mut [gradient::FillFit],
    face_color: &[usize],
    face_fade: &[Option<Fade>],
    pal: &Palette,
) {
    let snapped = color::snap::snap_flat_fills(labels, w, h, face_fill, face_color, pal, |f| {
        face_fade.get(f).is_some_and(Option::is_some)
    });
    let thin = paint_thin_faces_their_ink(labels, (w, h), (rgb, alpha), face_fill, face_color, pal);
    crate::diag!(
        "fills",
        "native alpha: snapped to their ink's colour: {snapped}; thin faces given their ink: {thin}"
    );
}

/// Where a face meets the ground the boundary is placed by its opacity there: a wash's one
/// opacity, and for a fade the mean over its pixels beside the clear ground. A glow has faded
/// out there and a bubble is at its strongest.
fn rim_alpha(
    labels: &[u16],
    (w, h): (usize, usize),
    face_fade: &[Option<Fade>],
    face_color: &[usize],
    pal: &Palette,
) -> Vec<f32> {
    let ink_alpha = |f: usize| pal.alpha.get(face_color[f]).copied().unwrap_or(1.0);
    let clear = |f: u16| {
        let f = usize::from(f);
        f < face_color.len() && face_fade[f].is_none() && ink_alpha(f) <= CLEAR_INK_ALPHA
    };
    let mut rim = vec![(0.0f32, 0u32); face_color.len()];
    if face_fade.iter().any(Option::is_some) {
        for (p, &f) in labels.iter().enumerate() {
            let Some(Some(fade)) = face_fade.get(usize::from(f)) else {
                continue;
            };
            if gradient::bands::recut::around(p, w, h).any(|q| clear(labels[q])) {
                let r = &mut rim[usize::from(f)];
                r.0 += fade.alpha.color_at((p % w) as f64, (p / w) as f64)[0];
                r.1 += 1;
            }
        }
    }
    (0..face_color.len())
        .map(|f| match &face_fade[f] {
            Some(_) if rim[f].1 > 0 => rim[f].0 / rim[f].1 as f32,
            Some(fade) => fade.rim_alpha(),
            None => ink_alpha(f),
        })
        .collect()
}

#[cfg(test)]
mod reference_tests;
#[cfg(test)]
mod tests;
