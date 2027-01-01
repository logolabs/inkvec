//! The bilevel and full-colour tracing pipelines (the third, centreline strokes, is in
//! [`crate::strokes`]), from an opaque raster to an SVG document and its report lines.
//!
//! The crate root prepares the image (intake, the restorer and SR pre-passes, the alpha
//! matte) and calls [`crate::strokes::run_strokes`], [`run_bilevel`] or [`run_color`];
//! the research entries call the colour pipeline with a hook on the trace. Each pipeline
//! runs the same three steps with its own tracer:
//!
//! * **trace** -- `inkvec_trace` finds the boundaries: bilevel contours, stroke
//!   centrelines, or the colour tracer's palette, labels and planar map of shared edges;
//! * **fit** -- `inkvec_fit` replaces each boundary's measured points by the curve that
//!   minimises the description length `χ²/2 + λ·k` (see `inkvec_fit::choice::boundary_cost`);
//! * **emit** -- [`crate::emit`] (or [`crate::mono`]) writes the document.
//!
//! Everything the colour pipeline does after its trace is [`finish_color`], split into
//! stages that are documented where they are defined. Output coordinates are the traced
//! raster's pixels, with pixel centres at integers; [`crate::post`] applies the output
//! options afterwards.

use crate::alpha::{self, AlphaRamp, AlphaSource, FaceAlpha};
use crate::areas;
use crate::args::{Args, TraceMode};
use crate::diag;
use crate::editable;
use crate::emit::{emit_bilevel, emit_color, ColorDoc, EmitOptions};
use crate::faces::FaceRings;
use crate::fast;
use crate::mirror_fit;
use crate::mono;
use crate::rings::repair_ring_crossings;
use crate::uncertainty;
use crate::units::{content_scale, in_content_units};
use inkvec_core::Point;
use inkvec_fit::{
    adjust_vertices, choice,
    curves::Segment,
    multimodel, optimal_polygon,
    primitives::{primitive_outline, PrimitiveFit, PrimitiveKind, PARAMS_RECT},
    FitConfig, FittedPath, Segmentation,
};
use inkvec_trace::{gradient, planar, regroup, trace_bilevel, ColorOptions, TraceOptions};

mod demote;
mod fit;
mod refit;
use demote::demote_imperceptible_gradient;
use fit::{fit_and_repair, Fits};
use refit::{refit_beside_strokes, welded, Scene};

/// The bilevel pipeline (`--bilevel`): the image thresholded to ink and paper, each
/// contour fitted with straight lines only, and written as one even-odd black path.
///
/// The Potrace-comparable mode. `inkvec_trace::trace_bilevel` extracts sub-pixel contours
/// from the coverage field; `optimal_polygon` chooses each contour's vertices by the same
/// MDL objective the colour fit uses, restricted to lines (a dynamic program, globally
/// optimal); `adjust_vertices` then moves each vertex towards the intersection of the lines
/// fitted either side of it, by at most four times the contour's largest sigma (at least a
/// pixel). Returns the SVG and three report lines.
pub(crate) fn run_bilevel(
    img: &inkvec_trace::Rgba,
    args: &Args,
    cfg: &FitConfig,
) -> (String, Vec<String>) {
    let (w, h) = (img.width, img.height);
    inkvec_core::progress::begin("contours");
    let (contours, field) = trace_bilevel(
        img,
        &TraceOptions {
            // Deliberately NOT in content units. `min_area` is a speckle floor: it removes
            // what noise makes, and noise does not scale with the raster. Scaled by s² it
            // was 32 px² at 512 and swallowed the 1-2 px gaps between a scribble's strokes
            // (abra_agency: tile error 602 -> 371 with the floor back in pixels; 60 real
            // brands at 512: dE00 worst 1.33 -> 0.96, p99 0.73 -> 0.58, params 0.69x -> 0.92x
            // of the artist's, 2026-09-05). The fit tolerances stay in content units.
            min_area: args.min_area,
        },
    );
    let measured: usize = contours.iter().map(|c| c.len()).sum();
    let s_content = content_scale(img, args);
    let contours: Vec<inkvec_core::Polyline> = contours
        .iter()
        .map(|c| in_content_units(c, s_content))
        .collect();
    inkvec_core::progress::begin("fit_dp");
    let segs: Vec<Segmentation> = contours.iter().map(|c| optimal_polygon(c, cfg)).collect();
    let anchors: usize = segs.iter().map(|s| s.segment_count()).sum();

    let paths: Vec<Vec<Point>> = contours
        .iter()
        .zip(&segs)
        .map(|(c, s)| {
            let max_shift = 4.0 * c.sigma.iter().copied().fold(0.0, f64::max).max(0.25);
            adjust_vertices(c, s, max_shift)
        })
        .collect();

    // Under monochrome the knock-out in `post_process` stands aside, so the paper is left
    // out here instead.
    let paper = !(args.monochrome && args.no_background);
    inkvec_core::progress::begin("emit");
    let svg = emit_bilevel(&paths, w, h, args.precision, paper);
    (
        svg,
        vec![
            format!(
                "coverage      sigma_alpha {:.5}   resolvedness {:.2}",
                field.sigma_alpha, field.saturation
            ),
            format!("contours      {}", contours.len()),
            format!(
                "anchors       {anchors}  (from {measured} measured points, {:.1}x reduction)",
                measured as f64 / anchors.max(1) as f64
            ),
        ],
    )
}

/// The colour pipeline, the default: [`run_color_impl`] with no research hook.
///
/// `img` is opaque (matted by the caller when the source had alpha, the true alphas in
/// `alpha_src`) and `cfg` comes from [`crate::units::fit_config`].
pub(crate) fn run_color(
    img: &inkvec_trace::Rgba,
    args: &Args,
    cfg: &FitConfig,
    alpha_src: Option<&AlphaSource>,
) -> Result<(String, Vec<String>), Stop> {
    run_color_impl(img, args, cfg, alpha_src, |_| {})
}

/// Research-only access to shared geometry between raster tracing and fitting.
/// The caller must preserve edge incidence, junction endpoints, and uncertainty.
#[cfg(feature = "research-guidance")]
pub fn trace_color_guided(
    img: &inkvec_trace::Rgba,
    args: &Args,
    guide: impl FnOnce(&mut inkvec_trace::ColorTrace),
) -> Result<(String, Vec<String>), Stop> {
    run_color_impl(img, args, &crate::units::fit_config(img, args), None, guide)
}

/// The tracer options the colour path runs with, as the command line asks for them, for a
/// `width` x `height` raster (the size decides whether `balanced` adds its boundary solve,
/// [`fast::solve_iters`]).
///
/// Extracted so that every entry into the colour tracer -- the shipped one and the
/// research ones below -- hands it the same options, rather than a hand-copied
/// approximation that drifts the first time a flag is added. The solve's wall-clock budget
/// is Quality's alone: balanced caps its solve by iterations, so its output does not depend
/// on the machine.
pub(crate) fn color_options(args: &Args, width: usize, height: usize) -> ColorOptions {
    let (deadline, boundary_ms) = if args.time_budget > 0.0 {
        (
            Some(
                inkvec_core::clock::Instant::now()
                    + std::time::Duration::from_secs_f64(args.time_budget * 0.6),
            ),
            // Only Quality's solve reads a clock; Fast runs none and balanced caps its own by
            // iterations. (Fast reads neither value, so this changes nothing there.)
            (!fast::on(args)).then(|| (args.time_budget * 0.25 * 1000.0).max(50.0) as u64),
        )
    } else {
        (None, None)
    };
    ColorOptions {
        merge_distance: args.merge_distance,
        max_colors: args.max_colors,
        // `Auto` should already have been resolved by `resolve_lossy`; if a caller skipped
        // that, treating it as "not known to be lossy" keeps a clean intake untouched.
        lossy_intake: args.lossy == inkvec_sr::Mode::On,
        restored: args.restored,
        undone: args.undone,
        colour_step: args.codec.as_ref().map_or(1.0, |c| c.colour_step()),
        codec_noise: args.codec_noise.clone(),
        exact_pixels: args.exact_pixels,
        subpixel: args.subpixel_net.then_some(inkvec_subpixel::scores),
        alpha_inks: args.cutout,
        native_alpha: args.native_alpha,
        simplify_faint: args.simplify_faint,
        deadline,
        boundary_ms,
        // A 2px floor is appropriate for the continuous bilevel path, but in colour
        // mode it lets anti-aliased edge samples become their own tiny faces. Those faces
        // split a smooth shared boundary into a literal pixel staircase before fitting.
        // Nine pixels removes that confetti on the grid canaries while long thin artwork
        // remains intact; an explicit --min-area always wins for deliberately tiny art.
        // A 9-pixel colour-mode floor was tried (2026-09-03) to absorb anti-aliased
        // stair-step faces and measured worse on the full 980-icon set: objective
        // 0.7885 vs 0.7673 with the 2 px floor, 508 icons worse / 171 better in dE00 -
        // it erased real dots and thin details more often than it removed confetti.
        // Blend absorption and residual carving handle the stair-steps at the label
        // level instead. The default therefore stays at the --min-area value (2 px).
        // An area: `price_in_raster_units` scales it by the round trip squared, not here.
        min_region: args.min_area.max(1.0) as usize,
        gradients: !args.no_gradients,
        fast: fast::on(args),
        absorb_blends: args.absorb_blends,
        boundary_iters: fast::solve_iters(args, width, height),
    }
}

/// Research-only: trace from a label map the caller produced, e.g. a network's.
///
/// The palette and labelling stages are replaced wholesale by `labels`; everything from
/// the planar map onwards, and the whole of the fit/repair/emit path below, is the
/// shipped one. See [`inkvec_trace::trace_color_from_labels`].
#[cfg(feature = "research-guidance")]
pub fn trace_color_from_labels_guided(
    img: &inkvec_trace::Rgba,
    args: &Args,
    labels: &[u16],
    n_labels: usize,
    guide: impl FnOnce(&mut inkvec_trace::ColorTrace),
) -> Result<(String, Vec<String>), Stop> {
    let opts = color_options(args, img.width, img.height);
    let mut sw = inkvec_trace::Stopwatch::start();
    let mut traced = inkvec_trace::trace_color_from_labels(img, &opts, labels, n_labels);
    guide(&mut traced);
    sw.mark("trace_total");
    finish_color(
        img,
        args,
        &crate::units::fit_config(img, args),
        None,
        traced,
    )
}

/// The colour pipeline: colour groups (`--merge-colors`) applied, the colour trace, the
/// research hook `guide` on the finished trace, then [`finish_color`]. The colour-group
/// report lines come first in the report.
///
/// Colour groups name fills a person saw in a trace, so a first trace finds them, the
/// image is recoloured by `regroup::apply`, and the real trace runs on the recoloured
/// image.
pub(crate) fn run_color_impl(
    img: &inkvec_trace::Rgba,
    args: &Args,
    cfg: &FitConfig,
    alpha_src: Option<&AlphaSource>,
    guide: impl FnOnce(&mut inkvec_trace::ColorTrace),
) -> Result<(String, Vec<String>), Stop> {
    let opts = color_options(args, img.width, img.height);
    let mut sw = inkvec_trace::Stopwatch::start();
    // Colour groups recolour the image, and everything after -- the trace and the fit that
    // checks itself against the pixels -- sees the recoloured one. See `regroup`.
    let regrouped;
    let (img, merge_report) = if args.merge_colors.is_empty() {
        (img, Vec::new())
    } else {
        // The groups name fills the caller saw in a trace, so they are found in one.
        let first = inkvec_trace::trace_color_full_with_alpha(
            img,
            &opts,
            alpha_src.map(|a| a.alpha.as_slice()),
        );
        inkvec_core::progress::begin("merge_colors");
        let (out, outcomes) = regroup::apply(img, &first, &args.merge_colors);
        sw.mark("merge_colors");
        regrouped = out;
        (&regrouped, merge_lines(&outcomes))
    };
    let mut traced = inkvec_trace::trace_color_full_with_alpha(
        img,
        &opts,
        alpha_src.map(|a| a.alpha.as_slice()),
    );
    guide(&mut traced);
    sw.mark("trace_total");
    let (svg, mut report) = finish_color(img, args, cfg, alpha_src, traced)?;
    report.splice(0..0, merge_report);
    Ok((svg, report))
}

/// One report line per colour group: what merged into what, and what matched nothing.
fn merge_lines(outcomes: &[regroup::GroupOutcome]) -> Vec<String> {
    let hex = |c: [f32; 3]| {
        let b = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
        format!("#{:02x}{:02x}{:02x}", b(c[0]), b(c[1]), b(c[2]))
    };
    outcomes
        .iter()
        .map(|o| {
            let mut line = match (o.target, o.gradient) {
                (Some(t), _) => {
                    let fills: Vec<String> = o.merged.iter().map(|&c| hex(c)).collect();
                    format!("merge colors  {} -> {}", fills.join(" + "), hex(t))
                }
                (None, true) => {
                    let fills: Vec<String> = o.merged.iter().map(|&c| hex(c)).collect();
                    format!("merge colors  {} -> one gradient", fills.join(" + "))
                }
                (None, false) => {
                    "merge colors  group left alone (fewer than two fills found)".to_string()
                }
            };
            if !o.unmatched.is_empty() {
                let missing: Vec<String> = o
                    .unmatched
                    .iter()
                    .map(|m| match m {
                        regroup::Member::Flat(c) => hex(*c),
                        regroup::Member::Gradient(s) => {
                            s.iter().map(|&c| hex(c)).collect::<Vec<_>>().join(">")
                        }
                    })
                    .collect();
                line.push_str(&format!("; not found in the trace: {}", missing.join(", ")));
            }
            line
        })
        .collect()
}

/// Why the colour pipeline stopped before producing an SVG.
///
/// Returned instead of exiting the process, so a library caller (the WASM build, the desk
/// app, a research harness) keeps control. Only the command line turns it into an exit code.
#[derive(Debug)]
pub enum Stop {
    /// The image is a single flat colour and `Args::strict` asked for that to be an error.
    FlatInput,
    /// `INKVEC_DUMP_MAP` asked for the planar map to be written instead of a trace, and it
    /// was written to this path.
    MapDumped(std::path::PathBuf),
    /// `INKVEC_DUMP_MAP` asked for the planar map, and writing it failed.
    MapDumpFailed(String),
}

impl std::fmt::Display for Stop {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Stop::FlatInput => {
                write!(
                    f,
                    "nothing to trace: the image is a single flat colour (--strict)"
                )
            }
            Stop::MapDumped(p) => write!(f, "planar map written to {}", p.display()),
            Stop::MapDumpFailed(e) => write!(f, "could not write the planar map dump: {e}"),
        }
    }
}

impl std::error::Error for Stop {}

/// Everything after the trace: fit each boundary, repair crossings, choose fills, and
/// emit. It reads nothing but the `ColorTrace` and the raster, which is what lets a
/// research entry swap the tracer out and keep the rest of the pipeline intact.
///
/// The stages, each a function below:
///
/// 1. [`dump_map`] -- `INKVEC_DUMP_MAP` stops here with the planar map written out.
/// 2. [`fit_boundaries`] -- one MDL fit per boundary, or a primitive where that is cheaper.
/// 3. [`repair_fits`] -- refit boundaries whose assembled rings cross themselves.
/// 4. [`apply_mirrors`] -- mirrored boundary pairs made to agree exactly.
/// 5. [`final_fills`] -- each face's fill model, imperceptible gradients demoted to flat.
/// 6. [`face_transparency`] -- what the emitter needs to know about alpha, per face.
/// 7. [`refit_to_pixels`] -- the drawing's numbers moved to where it renders closest to the
///    image, and its pieces changed where the pixels are worth it (Quality).
/// 8. `--editability` passes and `--monochrome`, when asked for.
/// 9. [`write_colour`] -- the document, flat or with translucent layers.
///
/// `img` is the raster that was traced (already matted when it had transparency, with the
/// true alphas in `alpha_src`); `cfg` the fit configuration from [`crate::units::fit_config`].
/// Returns the SVG and the report lines, or a [`Stop`].
fn finish_color(
    img: &inkvec_trace::Rgba,
    args: &Args,
    cfg: &FitConfig,
    alpha_src: Option<&AlphaSource>,
    traced: inkvec_trace::ColorTrace,
) -> Result<(String, Vec<String>), Stop> {
    let (w, h) = (img.width, img.height);
    dump_map(args, &traced, w, h)?;
    refuse_flat(args, &traced)?;
    let mut sw = inkvec_trace::Stopwatch::start();
    inkvec_core::progress::begin("fit_dp");
    let measured: usize = traced.map.edges.iter().map(|e| e.points.len()).sum();
    let fast = fast::on(args);
    let (order, fits, repaired) = fit_and_repair((img, args, cfg), &traced, &mut sw);
    let Fits {
        polys,
        lambda_scales,
        mut fitted,
        mut prims,
        ..
    } = fits;

    let (n_line, n_cubic) = segment_counts(&fitted);
    let mirrored_fits = apply_mirrors(&traced.symmetry, &mut fitted, &mut prims);
    let fills = final_fills(
        traced.face_fill,
        &traced.face_color,
        &traced.palette,
        args.no_gradients,
    );
    sw.mark("fills");
    let alpha = face_transparency(
        img,
        args,
        alpha_src,
        &traced.face_color,
        &traced.palette,
        &traced.labels,
        &traced.face_fade,
    );
    let scene = Scene {
        map: &traced.map,
        symmetry: &traced.symmetry,
        fills: &fills,
        alpha: alpha_src.zip(traced.face_alpha.as_deref()),
        order: &order,
        clear: &alpha.clear,
        opacity: &alpha.opacity,
        labels: &traced.labels,
    };
    let given = (img, args, cfg);
    let welded = welded(given, traced.refit, &scene, (&mut fitted, &prims));
    let map = welded.as_ref().map_or(&traced.map, |(map, _)| map);
    let scene = Scene { map, ..scene };
    let ribbons = traced
        .refit
        .then(|| refit_beside_strokes(given, &scene, (&mut fitted, &mut prims), &mut sw));
    (welded.iter()).for_each(|(_, w)| w.settle(&mut fitted));
    inkvec_core::progress::begin("emit");

    // Editability mode: post-fit structure passes, each edit priced by MDL (editable::price).
    if args.editability {
        let stats = editable::edit_all(&polys, &mut fitted, &prims, &order, cfg, w.max(h));
        diag::stage(args.quiet, || stats.summary());
    }
    let ribbons = ribbons.unwrap_or_else(|| scene.strokes(args, cfg, (&fitted, &prims)));
    ribbons.report(args.quiet);
    let doc = ColorDoc {
        order: &order,
        fitted: &fitted,
        prims: &prims,
        fill_fits: &fills,
        pal: &traced.palette,
        face_color: &traced.face_color,
        clear: &alpha.clear,
        opacity: &alpha.opacity,
        alpha_ramps: &alpha.alpha_ramps,
        fades: &alpha.fades,
        layers: None,
        matte: alpha.matte,
        ribbons: &ribbons,
        w,
        h,
        evidence: crate::harmonize::Evidence::kept(&polys, &lambda_scales, cfg),
    };
    let (svg, mono_line) = write_document(&doc, map, &traced.labels, args, fast);
    sw.mark("emit");
    write_uncertainty(args, &svg, map);

    let report = report_lines(
        args,
        fast.then_some((w, h)),
        mono_line,
        ColourReport {
            palette: traced.palette.len(),
            faces: traced.face_color.len(),
            gradients: gradient_count(&fills),
            edges: traced.map.edges.len(),
            primitives: prims.iter().filter(|p| p.is_some()).count(),
            boundary: traced.boundary_opt.as_ref(),
            symmetry: &traced.symmetry,
            symmetrised: traced.symmetrised,
            mirrored_fits,
            repaired,
            n_line,
            n_cubic,
            measured,
        },
    );
    Ok((svg, report))
}

/// The document's SVG, and what `--monochrome` has to report.
///
/// Monochrome: the ink faces as one black shape, from the same fitted edges. It replaces the
/// colour document, and with it the layer form, which only ever repaints colours.
fn write_document(
    doc: &ColorDoc,
    map: &planar::PlanarMap,
    labels: &[u16],
    args: &Args,
    fast: bool,
) -> (String, Option<String>) {
    if args.monochrome {
        let (svg, line) = monochrome(doc, map, labels, args);
        (svg, Some(line))
    } else {
        let opts = emit_options(args, fast);
        let (faces, fills) = (doc.face_color, doc.fill_fits);
        let layers = alpha::recover_layers(args, map, faces, fills, doc.pal, labels);
        (write_colour(doc, &opts, map, layers, args.quiet), None)
    }
}

/// Warn about an image of one flat colour, or stop there under `--strict`.
fn refuse_flat(args: &Args, traced: &inkvec_trace::ColorTrace) -> Result<(), Stop> {
    if traced.palette.len() <= 1 {
        diag::warn(|| "warning: nothing to trace -- the image is a single flat colour".into());
        if args.strict {
            return Err(Stop::FlatInput);
        }
    }
    Ok(())
}

/// How many faces are filled with a gradient rather than a flat colour.
fn gradient_count(fills: &[gradient::FillFit]) -> usize {
    fills
        .iter()
        .filter(|f| !matches!(f.model, gradient::FillModel::Flat(_)))
        .count()
}

/// The colour pipeline's report: fast or balanced mode's line first when the Fast engine
/// ran (`fast` is then the traced raster's size), then the monochrome line when there is
/// one, then the stage lines of `r`.
fn report_lines(
    args: &Args,
    fast: Option<(usize, usize)>,
    mono_line: Option<String>,
    r: ColourReport,
) -> Vec<String> {
    let mut report = match fast {
        Some((w, h)) => vec![fast::report(args, w, h)],
        None => Vec::new(),
    };
    report.extend(mono_line);
    report.extend(r.lines());
    report
}

/// The emitter's options, from the command line. Harmonizing is skipped in fast mode, and on a
/// draft, which is only looked at. Shapes are completed behind others even there: that keeps the
/// ground out of the seams between them, which can be seen.
fn emit_options(args: &Args, fast: bool) -> EmitOptions {
    EmitOptions {
        cutout: args.cutout,
        native: args.native_alpha,
        no_background: args.no_background,
        precision: args.precision,
        harmonize: args.harmonize && !fast && !args.draft,
        harmonize_threshold: args.harmonize_threshold,
        use_symbols: args.use_symbols,
        layers: !fast && crate::layers::enabled(),
        underlap: crate::seams::underlap_width(args.draft),
    }
}

/// `--monochrome`: every face classified as ink or ground ([`crate::mono`]) and the ink
/// written as one black even-odd path, from the same fitted edges `doc` holds. Returns the
/// document and its report line.
fn monochrome(
    doc: &ColorDoc,
    map: &planar::PlanarMap,
    labels: &[u16],
    args: &Args,
) -> (String, String) {
    let ground = mono::classify(&mono::Trace {
        map,
        order: doc.order,
        fitted: doc.fitted,
        labels,
        fills: doc.fill_fits,
        face_color: doc.face_color,
        pal: doc.pal,
        clear: doc.clear,
        opacity: doc.opacity,
    });
    let svg = mono::emit(
        map,
        &ground.ink,
        doc.fitted,
        doc.prims,
        args.no_background,
        doc.w,
        doc.h,
        args.precision,
    );
    (svg, mono::report(&ground))
}

/// `INKVEC_DUMP_MAP=<path>`: write the planar map and stop, for label generation, which
/// needs the map and nothing after it.
///
/// It writes the map in a compact binary form and stops before the curve fit, which is
/// half the run. Format (little endian): u32 w, h, n_labels, n_edges; then per edge u32
/// left, right, u8 closed, u32 n, then n x (f32 x, f32 y, f32 sigma), coordinates in px of
/// the traced raster. Same intake as a trace. The [`Stop`] to hand back -- written, or the
/// write failed -- is the error; nothing happens when the variable is not set, or on the draft
/// that [`crate::undo`] compares with the picture.
fn dump_map(
    args: &Args,
    traced: &inkvec_trace::ColorTrace,
    w: usize,
    h: usize,
) -> Result<(), Stop> {
    let Some(path) = inkvec_core::env::path("INKVEC_DUMP_MAP").filter(|_| !args.draft) else {
        return Ok(());
    };
    let mut buf: Vec<u8> = Vec::new();
    let m = &traced.map;
    for v in [w as u32, h as u32, m.n_labels as u32, m.edges.len() as u32] {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    for e in &m.edges {
        buf.extend_from_slice(&(e.left as u32).to_le_bytes());
        buf.extend_from_slice(&(e.right as u32).to_le_bytes());
        buf.push(u8::from(e.closed));
        buf.extend_from_slice(&(e.points.len() as u32).to_le_bytes());
        for (k, p) in e.points.iter().enumerate() {
            let s = e.sigma.get(k).copied().unwrap_or(0.1);
            buf.extend_from_slice(&(p.x as f32).to_le_bytes());
            buf.extend_from_slice(&(p.y as f32).to_le_bytes());
            buf.extend_from_slice(&(s as f32).to_le_bytes());
        }
    }
    Err(match std::fs::write(&path, buf) {
        Ok(()) => Stop::MapDumped(path),
        Err(e) => Stop::MapDumpFailed(e.to_string()),
    })
}

/// The number of line and of cubic segments across all fitted boundaries (arcs are
/// counted in neither).
fn segment_counts(fitted: &[FittedPath]) -> (usize, usize) {
    let count = |want: fn(&Segment) -> bool| {
        fitted
            .iter()
            .flat_map(|f| f.segments.iter())
            .filter(|s| want(s))
            .count()
    };
    (
        count(|s| matches!(s, Segment::Line(..))),
        count(|s| matches!(s, Segment::Cubic(..))),
    )
}

/// Stage 4: make mirrored boundaries agree exactly. Returns how many fits were reflected
/// or centred.
///
/// Every stage above is free to break a mirror by breaking a tie, and the fitter breaks
/// them most of all: a dynamic program walks one boundary forwards and its reflection
/// backwards, and can segment them differently. So the fits are made to agree here,
/// after everyone else has finished: one boundary of each mirrored pair keeps its own
/// fit, and its partner takes that fit reflected (and reversed where the pairing walks it
/// the other way). Exact by construction, and no search.
fn apply_mirrors(
    symmetry: &inkvec_trace::symmetry::Symmetry,
    fitted: &mut [FittedPath],
    prims: &mut [Option<PrimitiveFit>],
) -> usize {
    let mut mirrored_fits = 0usize;
    if symmetry.is_empty() {
        return mirrored_fits;
    }
    for k in 0..fitted.len() {
        // A shape that is its own reflection keeps its fit; where that fit is a
        // primitive, centring it on the axis makes it symmetric exactly.
        for m in symmetry.self_mirrors(k) {
            if let Some(pf) = prims.get(k).and_then(|p| p.as_ref()) {
                let centred = inkvec_trace::symmetry::centre_primitive(pf, m);
                prims[k] = Some(centred);
                mirrored_fits += 1;
            }
        }
        let Some((m, pr)) = symmetry.mirror_of(k) else {
            continue;
        };
        if pr.edge >= fitted.len() {
            continue;
        }
        let mut path = inkvec_trace::symmetry::reflect_path(&fitted[pr.edge], m);
        if pr.rev {
            path = path.reversed();
        }
        fitted[k] = path;
        prims[k] = prims[pr.edge]
            .as_ref()
            .map(|pf| inkvec_trace::symmetry::reflect_primitive(pf, m));
        mirrored_fits += 1;
    }
    mirrored_fits
}

/// Stage 5: each face's fill model as it will be written.
///
/// A region shaded by a gradient is one region, not a stack of flat bands: fitting it as a
/// gradient replaces a pile of near-duplicate faces with four numbers and two stops, and
/// the same MDL objective decides whether the evidence supports that. What the tracer
/// chose is kept, except that `--no-gradients` paints every face its palette ink (black
/// when it has none) and a gradient nobody could see is demoted to its mean
/// ([`demote_imperceptible_gradient`]).
fn final_fills(
    face_fill: Vec<gradient::FillFit>,
    face_color: &[usize],
    pal: &inkvec_trace::Palette,
    no_gradients: bool,
) -> Vec<gradient::FillFit> {
    face_fill
        .into_iter()
        .enumerate()
        .map(|(fi, f)| {
            if no_gradients {
                let c = face_color
                    .get(fi)
                    .and_then(|&ci| pal.rgb.get(ci))
                    .copied()
                    .unwrap_or([0.0, 0.0, 0.0]);
                gradient::FillFit {
                    model: gradient::FillModel::Flat(c),
                    ..f
                }
            } else {
                demote_imperceptible_gradient(f)
            }
        })
        .collect()
}

/// Per face, what the emitter needs to know about transparency: [`face_transparency`].
struct Transparency {
    /// Transparent in the source: a hole, not a colour.
    clear: Vec<bool>,
    /// The opacity to write, 1.0 for opaque.
    opacity: Vec<f32>,
    /// The colour the image was composited onto before tracing, sRGB 0..1.
    matte: [f32; 3],
    /// A linear fade of one colour, as a two-stop gradient of `stop-opacity`.
    alpha_ramps: Vec<Option<AlphaRamp>>,
    /// A fade traced natively: (opacity profile, colour profile).
    fades: Vec<Option<(gradient::FillModel, gradient::FillModel)>>,
}

/// Stage 6: per-face transparency, from the source's alpha ([`alpha::face_alpha`]) and,
/// when transparency was traced natively, from the palette's own inks.
///
/// Traced natively, a face's opacity is its ink's: the palette found the ink *as* a
/// colour at an opacity, so a band of a fade is one opacity by construction, where the
/// flatness test in `face_alpha` would call it varying and bake it opaque. An ink under
/// 0.05 opacity is clear and one over 0.98 opaque. The ramp fit stays for the faces the
/// palette did find opaque.
fn face_transparency(
    img: &inkvec_trace::Rgba,
    args: &Args,
    alpha_src: Option<&AlphaSource>,
    face_color: &[usize],
    pal: &inkvec_trace::Palette,
    traced_labels: &[u16],
    face_fade: &[Option<inkvec_trace::native::Fade>],
) -> Transparency {
    let (w, h) = (img.width, img.height);
    let FaceAlpha {
        mut clear,
        mut opacity,
        matte,
        alpha_ramps,
    } = alpha::face_alpha(img, args, alpha_src, face_color, traced_labels, w, h);
    if args.native_alpha && alpha_src.is_some() {
        for (f, &ink) in face_color.iter().enumerate() {
            let a = pal.alpha.get(ink).copied().unwrap_or(1.0);
            if let Some(c) = clear.get_mut(f) {
                *c = a < 0.05;
            }
            if let Some(o) = opacity.get_mut(f) {
                *o = if a < 0.05 || a > 0.98 { 1.0 } else { a };
            }
        }
        // A fade is translucent throughout, so it is punched out of whatever paints under
        // it exactly as a wash is; its opacity is written by its gradient's stops, and the
        // number here only has to say "below one".
        for (f, fade) in face_fade.iter().enumerate() {
            if fade.is_some() {
                if let Some(c) = clear.get_mut(f) {
                    *c = false;
                }
                if let Some(o) = opacity.get_mut(f) {
                    *o = 0.5;
                }
            }
        }
    }
    let fades: Vec<Option<(gradient::FillModel, gradient::FillModel)>> = (0..face_color.len())
        .map(|f| {
            face_fade
                .get(f)
                .cloned()
                .flatten()
                .map(|fd| (fd.alpha, fd.color))
        })
        .collect();
    Transparency {
        clear,
        opacity,
        matte,
        alpha_ramps,
        fades,
    }
}

/// The faces a layer covers, merged into the ground beneath them.
///
/// A layer cuts every shape it crosses into pieces, and painting those pieces back is
/// what makes the layer form *bigger* than the flat one: the cut is drawn twice, once
/// on each side, and neither drawing means anything once the layer is composited over
/// them. Relabelling the pieces to a single face makes the cut interior, and an
/// interior edge belongs to no ring — so it stops being written at all, and the
/// geometry is untouched otherwise. The boundary points, their fits and their sigmas
/// are per *edge* and are not disturbed by any of this.
///
/// `remap[f]` is the label face `f` becomes; a label past its end is left as it is.
fn merge_map(map: &planar::PlanarMap, remap: &[u16]) -> planar::PlanarMap {
    let mut out = map.clone();
    for e in out.edges.iter_mut() {
        let l = remap.get(e.left as usize).copied().unwrap_or(e.left);
        let r = remap.get(e.right as usize).copied().unwrap_or(e.right);
        if l == r {
            // Interior now: `face_edge_order` skips a label out of range, which is how
            // an edge leaves every ring without disturbing the indices the fits use.
            e.left = u16::MAX;
            e.right = u16::MAX;
        } else {
            e.left = l;
            e.right = r;
        }
    }
    out
}

/// Stage 8: the colour document, as `doc` describes it (`doc.layers` is ignored), with or
/// without the recovered translucent `layers`.
///
/// Both forms of the document, costed against each other.
///
/// A layer is only worth having if it says the same thing in fewer marks. It repaints
/// the faces it covers with the ground and composites itself over them, so the image is
/// identical either way and the whole decision is a parameter count — the same test
/// every fill model and every arc has to pass, with the residual term equal on both
/// sides. Where the layer does not pay, the flat form is what is written.
fn write_colour(
    doc: &ColorDoc,
    opts: &EmitOptions,
    map: &planar::PlanarMap,
    layers: Option<inkvec_trace::alpha::AlphaAnalysis>,
    quiet: bool,
) -> String {
    let flat_doc = ColorDoc {
        layers: None,
        ..*doc
    };
    let Some(an) = layers.as_ref().filter(|an| !an.layers.is_empty()) else {
        return emit_color(&flat_doc, opts);
    };
    let flat = emit_color(&flat_doc, opts);
    // Every face a layer covers is relabelled onto the ground it belongs with, so
    // the cuts the layer made stop being drawn at all.
    let mut remap: Vec<u16> = (0..map.n_labels as u16).collect();
    for l in &an.layers {
        for &f in &l.faces {
            if f >= map.n_labels {
                continue;
            }
            let base = an.base_rgb.get(f).copied().unwrap_or([0.0, 0.0, 0.0]);
            // The ground this piece belongs with: a face not under the layer whose
            // own colour is the colour underneath this one.
            let host = (0..map.n_labels).find(|&g| {
                g != f
                    && !l.faces.contains(&g)
                    && an
                        .base_rgb
                        .get(g)
                        .is_some_and(|c| inkvec_trace::color::de00(*c, base) < 1.0)
            });
            if let Some(g) = host {
                remap[f] = g as u16;
            }
        }
    }
    let merged = merge_map(map, &remap);
    let order_m = planar::face_edge_order(&merged);
    // The layer's own outline, by the same trick: its pieces become one face, so
    // the cuts *inside* the layer stop being drawn as well. Without this the layer
    // path repeats every edge the ground merge just removed, and the document comes
    // out with fewer shapes and more coordinates, which is not simpler.
    let layer_shapes: Vec<FaceRings> = an
        .layers
        .iter()
        .map(|l| {
            let Some(&first) = l.faces.first() else {
                return Vec::new();
            };
            let mut remap_l: Vec<u16> = (0..map.n_labels as u16).collect();
            for &f in &l.faces {
                if f < map.n_labels {
                    remap_l[f] = first as u16;
                }
            }
            planar::face_edge_order(&merge_map(map, &remap_l))
                .get(first)
                .cloned()
                .unwrap_or_default()
        })
        .collect();
    let layered = emit_color(
        &ColorDoc {
            order: &order_m,
            layers: Some((an, &layer_shapes)),
            ..*doc
        },
        opts,
    );
    let cost = |doc: &str| -> (usize, usize) {
        let shapes = ["<path", "<rect", "<circle", "<ellipse"]
            .iter()
            .map(|t| doc.matches(t).count())
            .sum::<usize>();
        (shapes, doc.len())
    };
    let (pf, bf) = cost(&flat);
    let (pl, bl) = cost(&layered);
    // Fewer shapes *and* not more coordinates. A document with fewer paths and
    // more numbers in them is not the simpler one, whatever the path count says.
    let pays = pl < pf && bl <= bf;
    diag::stage(quiet, || {
        format!(
            "                as layers {pl} shapes / {bl} bytes, flat {pf} / {bf}: {}",
            if pays { "kept" } else { "dropped" }
        )
    });
    if pays {
        layered
    } else {
        flat
    }
}

/// `--uncertainty <path>`: write the confidence bands of the traced boundaries beside the
/// document (see [`crate::uncertainty`]). A write failure is reported and does not fail
/// the trace.
fn write_uncertainty(args: &Args, svg: &str, map: &planar::PlanarMap) {
    let Some(path) = &args.uncertainty else {
        return;
    };
    let bands = uncertainty::bands_svg(svg, &map.edges, map.width, map.height, args.uncertainty_k);
    if let Err(e) = std::fs::write(path, bands) {
        diag::warn(|| {
            format!(
                "could not write the confidence bands to {}: {e}",
                path.display()
            )
        });
    }
}

/// The numbers the colour pipeline reports: one line per stage, in [`ColourReport::lines`].
struct ColourReport<'a> {
    /// Palette entries.
    palette: usize,
    /// Faces of the planar map.
    faces: usize,
    /// Faces written with a gradient fill.
    gradients: usize,
    /// Shared edges of the planar map.
    edges: usize,
    /// Edges written as one primitive.
    primitives: usize,
    /// What the global boundary solve did, if it gained anything.
    boundary: Option<&'a inkvec_trace::boundary_opt::Report>,
    /// The label map's mirrors.
    symmetry: &'a inkvec_trace::symmetry::Symmetry,
    /// Boundary points the symmetry pass averaged.
    symmetrised: usize,
    /// Fits reflected or centred by [`apply_mirrors`].
    mirrored_fits: usize,
    /// Boundaries refitted to stop rings crossing.
    repaired: usize,
    /// Line segments fitted, before mirroring.
    n_line: usize,
    /// Cubic segments fitted, before mirroring.
    n_cubic: usize,
    /// Boundary points measured by the tracer.
    measured: usize,
}

impl ColourReport<'_> {
    /// The report lines, in pipeline order.
    fn lines(&self) -> [String; 6] {
        let (n_line, n_cubic, measured) = (self.n_line, self.n_cubic, self.measured);
        let (symmetrised, mirrored_fits, repaired) =
            (self.symmetrised, self.mirrored_fits, self.repaired);
        let n_grad = self.gradients;
        let anchors = n_cubic + n_line;
        [
            format!(
                "palette       {} colours, {} faces ({n_grad} gradient)",
                self.palette, self.faces
            ),
            format!(
                "planar map    {} shared edges ({} primitive)",
                self.edges, self.primitives
            ),
            self.boundary.map_or_else(
                || "boundary solve  no gain".to_string(),
                |r| {
                    format!(
                        "boundary solve  E {:.1} -> {:.1} in {} iteration(s), {} point(s) moved{}",
                        r.before,
                        r.after,
                        r.iters,
                        r.moved,
                        if r.scale < 1.0 {
                            format!(", scaled to {:.0}% to stay simple", r.scale * 100.0)
                        } else {
                            String::new()
                        }
                    )
                },
            ),
            if self.symmetry.is_empty() {
                "symmetry      none in the label map".to_string()
            } else {
                format!(
                    "symmetry      {} mirror(s), {symmetrised} point(s) averaged, {mirrored_fits} fit(s) reflected",
                    self.symmetry.mirrors.len()
                )
            },
            format!("repair        {repaired} boundary refit(s) to stop rings crossing"),
            format!(
                "segments      {anchors}  ({n_line} line, {n_cubic} cubic) from {measured} measured points, {:.1}x reduction",
                measured as f64 / anchors.max(1) as f64
            ),
        ]
    }
}

#[cfg(test)]
#[path = "pipeline_tests.rs"]
mod tests;
