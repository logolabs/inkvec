//! The finished drawing against the image it was traced from (Quality).

use super::fit::scaled;
use super::*;
use crate::rings::nesting;
use inkvec_trace::boundary_opt::refit;

/// How many times the document will write each boundary: once for every painted face that has
/// it on its outline, since a face's holes are painted over and not drawn
/// ([`crate::emit::emit_color`]).
pub(super) fn times_written(
    order: &[FaceRings],
    fitted: &[FittedPath],
    clear: &[bool],
) -> Vec<u32> {
    let mut written = vec![0; fitted.len()];
    let outer = nesting(order, fitted).outer;
    for (f, (face, outline)) in order.iter().zip(outer).enumerate() {
        if clear.get(f) == Some(&true) {
            continue;
        }
        for &(k, _) in outline.iter().flat_map(|&r| &face[r]) {
            written[k] += 1;
        }
    }
    written
}

/// What the drawing's curves are the outlines of, for [`refit_to_pixels`].
#[derive(Clone, Copy)]
pub(super) struct Scene<'a> {
    pub map: &'a planar::PlanarMap,
    pub symmetry: &'a inkvec_trace::symmetry::Symmetry,
    pub fills: &'a [gradient::FillFit],
    /// The image's alpha and each face's, where they are known.
    pub alpha: Option<(&'a AlphaSource, &'a [f32])>,
    pub order: &'a [FaceRings],
    /// Per face, whether it is a hole.
    pub clear: &'a [bool],
    /// Each face's opacity.
    pub opacity: &'a [f32],
    /// The traced label map.
    pub labels: &'a [u16],
}

impl Scene<'_> {
    /// Stroke detection (on by default, `--no-detect-strokes` off): stroke-drawn faces
    /// written as strokes.
    pub(super) fn strokes(
        &self,
        args: &Args,
        cfg: &FitConfig,
        (fitted, prims): (&[FittedPath], &[Option<PrimitiveFit>]),
    ) -> crate::ribbons::Ribbons {
        let drawn = crate::ribbons::Drawn {
            map: self.map,
            order: self.order,
            fitted,
            prims,
            fills: self.fills,
            clear: self.clear,
            opacity: self.opacity,
            labels: self.labels,
        };
        crate::ribbons::stage(args, cfg, fast::on(args), drawn)
    }
}

/// [`refit_to_pixels`], with [`Scene::strokes`] run beside it.
///
/// Strokes are weighed against the outlines on the measured points, which both were fitted
/// to: so against the outlines as they were fitted, not as the refit leaves them, and neither
/// has to wait for the other.
pub(super) fn refit_beside_strokes(
    (img, args, cfg): (&inkvec_trace::Rgba, &Args, &FitConfig),
    scene: &Scene,
    (fitted, prims): (&mut Vec<FittedPath>, &mut Vec<Option<PrimitiveFit>>),
    sw: &mut inkvec_trace::Stopwatch,
) -> crate::ribbons::Ribbons {
    let (f, p) = (fitted.clone(), prims.clone());
    together(
        || scene.strokes(args, cfg, (&f, &p)),
        || refit_to_pixels((img, args, cfg), scene, (fitted, prims), sw),
    )
}

/// The map with one junction for every two that are really one ([`refit::weld`]), the drawing with it.
/// `None` if there are none, without a `refit` and in another mode than Quality.
pub(super) fn welded(
    (img, args, cfg): (&inkvec_trace::Rgba, &Args, &FitConfig),
    refit: bool,
    scene: &Scene,
    (fitted, prims): (&mut Vec<FittedPath>, &[Option<PrimitiveFit>]),
) -> Option<(planar::PlanarMap, refit::weld::Welded)> {
    if !refit || args.mode != TraceMode::Quality {
        return None;
    }
    let cfg = scaled(cfg, args.lambda_scale);
    let drawing = (fitted.clone(), prims.to_vec());
    let of = seen((img, args), scene, &drawing.0, |target, mirror| {
        refit::weld::worth(scene.map, target, &cfg, &drawing, mirror)
    });
    if of.is_empty() {
        return None;
    }
    let mut map = scene.map.clone();
    let done = refit::weld::weld(&mut map, fitted, prims, |k| of.contains(&k));
    diag::stage(args.quiet, || {
        format!(
            "corners       {} pairs of junctions are one point",
            done.count()
        )
    });
    Some((map, done))
}

/// Call `with` what a refit of `fitted` is judged by.
fn seen<T>(
    (img, args): (&inkvec_trace::Rgba, &Args),
    scene: &Scene,
    fitted: &[FittedPath],
    with: impl FnOnce(&refit::Target, &refit::Mirror) -> T,
) -> T {
    // The image as the trace saw it.
    let rgb = img.composited([1.0, 1.0, 1.0]);
    let models: Vec<gradient::FillModel> = scene.fills.iter().map(|f| f.model.clone()).collect();
    let target = refit::Target {
        rgb: &rgb,
        alpha: scene.alpha.map(|(a, f)| (a.alpha.as_slice(), f)),
        fills: &models,
        symmetry: scene.symmetry,
        decimals: crate::pathdata::emit_decimals(args.precision),
        written: &times_written(scene.order, fitted, scene.clear),
        noise: if args.undone {
            refit::pieces::NOISE_LEFT
        } else {
            refit::pieces::NOISE
        },
    };
    let mirror = |f: &mut [FittedPath], p: &mut [Option<PrimitiveFit>]| {
        apply_mirrors(scene.symmetry, f, p);
    };
    with(&target, &mirror)
}

/// Fit the finished drawing to the image it was traced from: move its numbers to where it
/// renders closest ([`inkvec_trace::boundary_opt::refit`]: same segments, same joins, same
/// count), then give stretches of it other pieces where the pixels are worth the numbers
/// (`refit::pieces`).
pub(super) fn refit_to_pixels(
    (img, args, cfg): (&inkvec_trace::Rgba, &Args, &FitConfig),
    scene: &Scene,
    (fitted, prims): (&mut Vec<FittedPath>, &mut Vec<Option<PrimitiveFit>>),
    sw: &mut inkvec_trace::Stopwatch,
) {
    inkvec_core::progress::begin("refit");
    let as_fitted = fitted.clone();
    seen((img, args), scene, &as_fitted, |target, mirror| {
        let report = refit::refit(scene.map, target, fitted, prims, mirror);
        if let Some(r) = &report {
            diag::stage(args.quiet, || {
                format!(
                    "refit         {} of {} parts, pixel error {:.4} -> {:.4}",
                    r.kept, r.parts, r.before, r.after
                )
            });
        }
        sw.mark("refit");
        // Good enough to see what the codec did to it.
        if args.draft && args.codec.is_some() {
            return;
        }
        let mut drawing = (std::mem::take(fitted), std::mem::take(prims));
        let stuck = report.map_or(Vec::new(), |r| r.stuck);
        let cfg = scaled(cfg, args.lambda_scale);
        let changes = refit::pieces::improve(scene.map, target, &cfg, &mut drawing, &stuck, mirror);
        (*fitted, *prims) = drawing;
        if let Some(c) = changes {
            diag::stage(args.quiet, || {
                format!(
                    "pieces        {} of {} changes, numbers {:+}, pixel error {:.4} -> {:.4}",
                    c.made, c.tried, c.numbers, c.before, c.after
                )
            });
        }
        sw.mark("pieces");
    });
}

/// Run `here` on this thread and `beside` on rayon's workers at the same time, or one after
/// the other where there is only one of them. `here` keeps the thread, and with it the
/// progress and the stage sink installed on it, which `rayon::join` would leave behind.
pub(super) fn together<T: Send>(beside: impl FnOnce() -> T + Send, here: impl FnOnce()) -> T {
    if rayon::current_num_threads() < 2 {
        here();
        return beside();
    }
    let mut out = None;
    rayon::in_place_scope(|s| {
        s.spawn(|_| out = Some(beside()));
        here();
    });
    out.expect("the scope ends when what it spawned has")
}
