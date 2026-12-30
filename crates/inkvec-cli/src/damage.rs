//! Evidence of damage of the input's own, which `--restore auto` and `--sr auto` need before
//! they act, besides the probe trace's residual.
//!
//! # Why the residual alone is not enough
//!
//! Both pre-passes decide `auto` on one signal: how far the input sits from its own probe
//! trace where the trace claims to be flat ([`inkvec_sr::detect::interior_residual`], above
//! `--restore-threshold` / `--sr-threshold`). Smooth shading in clean, gradient-heavy art
//! reads as that residual too. Measured with `--restore auto` on the gate's opaque 512 px tier
//! (`quality-512ssop`, PNG renders, 2026-10-10): the restorer ran on 7 of 246 clean icons, all
//! Noto emoji with shading, and the condition read dE00 +4.49 % and geom +13.9 %
//! (`emoji_u1f5a8` geom 0.19 -> 3.05, `emoji_u1f469_1f3fb_200d_1f52c` dE00 0.22 -> 0.53).
//!
//! So `auto` acts only when the pixels or the file say the input was damaged, independently
//! of the residual:
//!
//! * the restorer, which undoes compression ([`compressed`]): a lossy container (`--lossy`,
//!   resolved from the file's first bytes), or JPEG ringing around the edges
//!   ([`inkvec_trace::coverage::ringing_score`] above the gate the palette's noise guard
//!   uses), which is how a JPEG re-saved as PNG is told;
//! * the upscaler, which undoes resampling as well ([`soft`]): either of those, or edges
//!   wider than a native render's (`coverage::intake_scale` above
//!   [`inkvec_trace::color::SOFT_INTAKE_EDGE`]).
//!
//! These are the three signals that open the palette's soft intake, and a clean render
//! passes none of them (`color::SOFT_RINGING`'s and `SOFT_INTAKE_EDGE`'s measurements over
//! the corpus).
//!
//! # Order
//!
//! The evidence is asked first and the residual only when there is some; without evidence
//! `--restore auto` makes no probe at all and the input takes the plain path. The residual
//! is the costly half: it needs the probe trace, rendered at full size. Measured on the gate's
//! transparent 512 px tier in Fast mode (246 icons, 2026-10-10), `auto` asking the residual
//! first cost 16.5 ms of CPU per icon on a 31 ms trace (the render and the residual), and the
//! ringing score 5.5 ms more where the residual fired. Both conditions are needed, so the
//! order changes no decision, only what a clean input pays: a lossy container is a flag, and
//! a lossless one costs the ringing score alone.

use inkvec_trace::{color, coverage, Rgba};

use crate::Args;

/// Why the input looks compressed, or `None` when nothing says so: `lossy` is the resolved
/// `--lossy` (`On` for a lossy container; `Auto` when the caller never resolved it, which
/// reads as "not known"), and the ringing is measured on the image over white when `pixels`
/// asks for it.
///
/// Fast mode does not: its whole trace of a 512 px icon costs about 31 ms of CPU, and the
/// ringing score 2.5 ms of it (2.7 ms on the opaque tier, 0.17 ms at 128 px; best of three,
/// 2026-10-10), which `auto` would add to every clean PNG. The container is a flag. What
/// Fast gives up is a JPEG re-saved as PNG: on the `web` tier's own pixels the score passes
/// the gate on 186 of 246 icons, and on the gate's clean tiers on none (128ss, 512ss, 512ssop).
pub(crate) fn compressed(img: &Rgba, lossy: inkvec_sr::Mode, pixels: bool) -> Option<&'static str> {
    if lossy == inkvec_sr::Mode::On {
        return Some("lossy file or noise");
    }
    if !pixels {
        return None;
    }
    let rgb = img.composited([1.0, 1.0, 1.0]);
    let gate = if img.width.min(img.height) >= color::RINGING_MIN_DIM {
        color::SOFT_RINGING_LARGE
    } else {
        color::SOFT_RINGING
    };
    (coverage::ringing_score(&rgb, img.width, img.height) > gate).then_some("ringing")
}

/// `args` with `--lossy auto` made a yes or a no: the container said yes
/// ([`crate::resolve_lossy`]), or the pixels are noisy ([`coverage::noisy`]).
///
/// Before the pixels were asked, a noisy PNG was traced as a clean one, every speck a shape:
/// `simple-icons/redsys` at 400 px with noise of 8 grey levels came back as 7,210 shapes in 434,786
/// bytes, and is 7 in 2,829 now. The stages after that were at it for minutes.
pub(crate) fn settled(args: Args, img: &Rgba) -> Args {
    let lossy = match args.lossy {
        inkvec_sr::Mode::Auto if coverage::noisy(img) => inkvec_sr::Mode::On,
        inkvec_sr::Mode::Auto => inkvec_sr::Mode::Off,
        told => told,
    };
    Args { lossy, ..args }
}

/// Why the input looks compressed or resampled, or `None`: [`compressed`], or edges wider
/// than a native render's.
pub(crate) fn soft(img: &Rgba, lossy: inkvec_sr::Mode) -> Option<&'static str> {
    compressed(img, lossy, true).or_else(|| {
        let rgb = img.composited([1.0, 1.0, 1.0]);
        (coverage::intake_scale(&rgb, img.width, img.height) > color::SOFT_INTAKE_EDGE)
            .then_some("wide edges")
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A flat two-colour image: no ringing, one-pixel edges.
    fn clean(w: usize, h: usize) -> Rgba {
        let mut data = Vec::with_capacity(w * h * 4);
        for p in 0..w * h {
            let v = if (p % w) < w / 2 { 0.1 } else { 0.9 };
            data.extend_from_slice(&[v, v, v, 1.0]);
        }
        Rgba {
            width: w,
            height: h,
            data,
        }
    }

    #[test]
    fn a_clean_render_shows_no_damage_and_a_lossy_container_does() {
        let img = clean(64, 64);
        assert_eq!(compressed(&img, inkvec_sr::Mode::Off, true), None);
        assert_eq!(compressed(&img, inkvec_sr::Mode::Auto, true), None);
        assert_eq!(soft(&img, inkvec_sr::Mode::Off), None);
        for pixels in [true, false] {
            assert_eq!(
                compressed(&img, inkvec_sr::Mode::On, pixels),
                Some("lossy file or noise")
            );
        }
        assert_eq!(soft(&img, inkvec_sr::Mode::On), Some("lossy file or noise"));
    }

    /// A dark disc on white, every value off by up to twenty grey levels.
    fn grainy() -> Rgba {
        let (n, mut seed) = (120usize, 11u32);
        let mut data = Vec::new();
        for i in 0..n * n {
            let (x, y) = ((i % n) as f32 - 59.5, (i / n) as f32 - 59.5);
            let ink = if x.hypot(y) < 40.0 { 0.15 } else { 0.95 };
            for _ in 0..3 {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                data.push(ink + ((seed >> 16) as f32 / 65_535.0 - 0.5) * 40.0 / 255.0);
            }
            data.push(1.0);
        }
        Rgba {
            width: n,
            height: n,
            data,
        }
    }

    #[test]
    fn noise_makes_auto_a_yes_and_off_stays_off() {
        use inkvec_sr::Mode;
        let of = |lossy, img: &Rgba| {
            let args = Args {
                lossy,
                ..Args::default()
            };
            settled(args, img).lossy
        };
        assert_eq!(of(Mode::Auto, &grainy()), Mode::On);
        assert_eq!(of(Mode::Auto, &clean(64, 64)), Mode::Off);
        assert_eq!(of(Mode::Off, &grainy()), Mode::Off);
        assert_eq!(of(Mode::On, &clean(64, 64)), Mode::On);
    }

    #[test]
    fn a_noisy_disc_is_a_disc_and_not_its_specks() {
        // 164 shapes when only the container was asked.
        let traced = crate::trace_image(grainy(), &Args::default()).expect("a trace");
        let shapes =
            ["<path", "<circle", "<rect", "<ellipse"].map(|tag| traced.svg.matches(tag).count());
        let shapes: usize = shapes.iter().sum();
        assert!(shapes <= 3, "{shapes} shapes: {}", traced.svg);
    }
}
