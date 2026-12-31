//! Raster analysis: from pixels to a planar map of coloured faces with fitted fills.
//!
//! Everything that decides *what is in the image* lives here. The crate above turns the
//! answer into SVG; the crate beside it fits curves to the boundaries this one finds.
//!
//! # The Quality pipeline, stage by stage
//!
//! [`trace_color_full_with_alpha`] runs these in order; the names are the stage names the
//! [`Stopwatch`] and the progress log report. Pixels are row-major, `p = y·w + x`, colours
//! sRGB `[0, 1]` composited onto white unless a stage says otherwise.
//!
//! 1. **noise, intake** ([`coverage`]): the pixel noise `σ` from the luminance, and
//!    whether the intake is soft (wide edges, a lossy container, JPEG ringing), which
//!    switches the palette's noise guard.
//! 2. **palette** ([`color::extract_palette_mdl`]): how many inks, and which.
//! 3. **labels** ([`color::label_image`]): the nearest ink per pixel; on a soft intake `σ`
//!    is then re-measured against the labels ([`regularize`]); with alpha inks,
//!    [`color::split_alpha_inks`].
//! 4. **despeckle** ([`regions::despeckle`]): components under `min_region` pixels go.
//! 5. **blend_absorb** ([`regions::absorb_blend_slivers`],
//!    [`regions::reassign_blend_pixels`]): anti-aliasing slivers and pixels go back to the
//!    inks they are blends of.
//! 6. **merge_bands** ([`gradient::bands`]): adjacent palette bands that one gradient
//!    explains become one label, and every label gets its fitted fill (flat, linear or
//!    radial, whichever pays).
//! 7. **carve** ([`gradient::carve`]): clusters of pixels no fill explains become labels of
//!    their own. On the opaque path the borders between fills of nearly one colour are then
//!    shortened (`gradient/borders.rs`).
//! 8. **fades** (native-alpha path only, `native/fade.rs`): translucent bands become one
//!    opacity gradient.
//! 9. **split** ([`regions::split_components`]): labels become faces, one per 4-connected
//!    component, each with its label's fill and ink.
//!
//! From here `finish_color_trace_alpha` takes over, shared by every entry point:
//!
//! 10. **saddles** (research only, `regions::merge_saddle_faces`);
//! 11. **build_map** ([`planar::build`]): faces, and the edges and junctions they share. In
//!     Quality, on a picture whose pixels are known to be exact, shapes that the labels have
//!     no pixel for are found first ([`fine`]), and their boundaries need no 13 and 14;
//! 12. **symmetry_detect** ([`symmetry::detect`]): mirrors of the label map;
//! 13. **refine_subpix** ([`planar::refine_subpixel_alpha`]): each boundary point moved to
//!     its sub-pixel position by unmixing the two faces' fills. Stages 12 and 13 both only
//!     read the lattice map, so they run side by side and are timed together as this one;
//! 14. **refine_junc** ([`planar::refine_junctions`]): where three or more faces meet;
//! 15. **boundary_opt** ([`boundary_opt`]): all boundary points solved at once against an
//!     exact coverage render of the image (Quality; Fast when `boundary_iters` caps it);
//! 16. **decode** (research only);
//! 17. **symmetry** ([`symmetry::enforce`]): mirrored boundaries made exactly symmetric.
//!
//! The result, a [`ColorTrace`], goes to the curve fitter (`inkvec-fit`, stage `fit_dp`)
//! and the SVG emitter in `inkvec-cli`. Fast mode ([`fast`]) and the native-alpha path
//! ([`native`]) replace stages 1–9 and share 10–17 (Fast skips 15 unless `--mode balanced`
//! caps it); [`trace_color_from_labels`] replaces
//! 2–5 with a caller's label map.
//!
//! Two things run beside that path rather than in it: [`alpha`] recovers a translucent
//! layer seen against two grounds, and [`centerline`] recovers strokes rather than
//! regions. `decode` is a research stage: compiled only with the `research` feature, and
//! off even then unless `INKVEC_DECODE` is set.
//!
//! One rule governs every stage: a model is kept only when it lowers squared residual
//! against the image by more than `lambda` times the parameters it adds.

// Pixel and channel loops here index several parallel arrays at once — coverage, labels,
// sigma and the image, all addressed by the same `p` — and the zip that would replace one
// index reads worse than the index does. Where a loop really does touch a single slice it
// is written as an iterator; this turns off the blanket suggestion, not the practice.
#![allow(clippy::needless_range_loop)]
// The doc comments explain the maths by pointing at the private helper that does each step.
// Those links resolve under `--document-private-items` and read as plain names in the public
// docs; broken links still fail the build.
#![allow(rustdoc::private_intra_doc_links)]

pub mod alpha;
pub mod boundary_opt;
pub mod centerline;
// Exact polygon clipping and pixel coverage: the stroke solve's, and in a `research` build
// also `decode`'s (the parts only `decode` calls are unused without it).
#[cfg_attr(not(feature = "research"), allow(dead_code))]
mod clip;
pub mod codec_noise;
pub mod color;
pub mod contour;
pub mod coverage;
#[cfg(feature = "research")]
pub mod decode;
pub mod diag;
pub mod evidence;
pub mod fast;
mod fine;
// Stages the colour entry points share; see the module docs.
mod front_end;
pub mod gradient;
pub mod grain;
#[cfg(feature = "research")]
pub mod ink_ideas;
mod load;
pub mod native;
pub mod occlusion;
pub mod planar;
pub mod regions;
pub mod regroup;
pub mod regularize;
// Stroke-drawn faces as centrelines plus one width, in the CLI's colour pipeline
// (`Options::detect_strokes`, on by default).
pub mod ribbon;
pub mod softness;
pub mod symmetry;
pub mod taper;

pub use codec_noise::CodecNoise;
use front_end::Faces;
use inkvec_core::progress;
use inkvec_core::Polyline;

pub use color::{Oklab, Palette};
pub use coverage::{CoverageField, Rgba};
pub use load::{
    decode_image, decode_image_capped, decoded_as_stored, load_image, load_image_capped,
    lossy_container, rgba8_capped, upright_dimensions, TraceError,
};
pub use planar::PlanarMap;
pub use regions::{
    absorb_blend_slivers, despeckle, dump_labels, reassign_blend_pixels, split_components,
};
#[cfg(feature = "research")]
pub use regions::{merge_saddle_faces, SADDLE_SIGMAS};

/// The clock behind [`ColorOptions::deadline`] and [`Stopwatch`], re-exported so a caller
/// can build a deadline with the same `Instant` type on every target.
pub use inkvec_core::clock;

/// Options for the bilevel path.
#[derive(Debug, Clone, Copy)]
pub struct TraceOptions {
    /// Discard contours enclosing less than this area, in square pixels.
    ///
    /// Potrace's `turdsize`, in continuous units. Note that this is *not* how sub-pixel
    /// features are meant to be preserved or removed — a 0.3px-wide stroke spanning the
    /// image has a large area and survives regardless. Speckle removal and feature
    /// preservation are different questions, and conflating them is how thin content
    /// gets destroyed.
    pub min_area: f64,
}

impl Default for TraceOptions {
    fn default() -> Self {
        Self { min_area: 1.0 }
    }
}

/// Full bilevel front end: image -> coverage -> sub-pixel contours with uncertainty.
pub fn trace_bilevel(img: &Rgba, opts: &TraceOptions) -> (Vec<Polyline>, CoverageField) {
    let field = coverage::bilevel_coverage(img);
    let mut polys = contour::trace(&field);
    polys.retain(|p| contour::signed_area(p).abs() >= opts.min_area);
    (polys, field)
}

/// Whether each pixel of a picture is the average of what it covers, which is what a renderer
/// makes, and no filter or codec has touched it since.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Exact {
    /// It is not, or nobody looked.
    #[default]
    No,
    /// It cannot be told. On a small, dense picture the drawing that would tell is itself wrong
    /// wherever a pixel shows two colours, unless it is read as if they were averages.
    Perhaps,
    /// It is.
    Yes,
}

/// Scores the sixteen sub-squares (four to a side, row by row) of some pixels for one ink, the
/// highest for where it most likely lies. It is given the picture's size, the ink's share of
/// every pixel, how far every pixel is from the ink's colour (premultiplied red, green, blue
/// and opacity, 0 to 1), and the pixels in question. `inkvec_subpixel::scores` is one.
pub type Subpixel = fn((usize, usize), &[f32], &[[f32; 4]], &[usize]) -> Vec<[f32; 16]>;

/// Options for the colour path.
#[derive(Debug, Clone)]
pub struct ColorOptions {
    /// OKLab distance below which two colours are one ink.
    pub merge_distance: f32,
    /// Maximum number of palette entries to recover.
    pub max_colors: usize,
    /// Drop regions smaller than this many pixels before building the map.
    pub min_region: usize,
    /// Fit gradient fills at all.
    ///
    /// Turning this off is a genuine fast path, not a cosmetic one. Gradient fitting is
    /// the dominant cost in the tracer: with every optional stage disabled a slow emoji
    /// still took 10.9s, and capping the palette — which is what feeds the per-region
    /// gradient search — took it to 6.3s. The CLI's `--no-gradients` used to replace the
    /// fitted model with a flat one *after* paying for the fit, so it changed the output
    /// and saved nothing.
    pub gradients: bool,
    /// Stop merging gradient bands once this instant has passed. The merge is the
    /// one stage whose cost grows with the square of the region count, and it is
    /// safe to stop early: an unmerged band is a correct fill, just a separate one.
    pub deadline: Option<clock::Instant>,
    /// Separate a region the source drew at one opacity into an ink of its own, instead of
    /// letting it merge with whatever it resembles once the image is matted opaque. See
    /// `color::split_alpha_inks`.
    pub alpha_inks: bool,
    /// Spend fewer coordinates on boundaries that are barely visible: the positional
    /// uncertainty handed to the fitter is inflated where the two inks meeting at an edge
    /// are close in colour. See `planar::refine_subpixel`.
    pub simplify_faint: bool,
    /// Wall-clock budget for the boundary solve. `None` (the
    /// default, and what a zero `--time-budget` gives) means no clock: the solve stops on
    /// its iteration count alone, so the result does not depend on how fast the machine is.
    pub boundary_ms: Option<u64>,
    /// The intake came out of a lossy codec, so the palette's noise guard must run even
    /// though the edges are sharp. See [`lossy_container`].
    pub lossy_intake: bool,
    /// The image came out of the restorer, which took the codec's damage out: Quality's codec
    /// clean-up (`fast::codec`) does not run, though the intake stays lossy for the palette.
    pub restored: bool,
    /// The codec's marks were taken out of the image before it came here, though not all of
    /// them: colours are still looked for as on a lossy intake, but the edges are true enough
    /// for the boundary solve and what follows it.
    pub undone: bool,
    /// Where they were, how far off its colours may still be.
    pub codec_noise: Option<std::sync::Arc<CodecNoise>>,
    /// Whether each pixel is the average of what it covers. Then Quality also looks for shapes
    /// finer than a pixel ([`fine`]); of anything else it would take the marks for shapes.
    pub exact_pixels: Exact,
    /// Says where inside a pixel each ink lies when shapes finer than a pixel are looked for;
    /// `None` is the plain enlargement.
    pub subpixel: Option<Subpixel>,
    /// Carry transparency natively: inks with opacity, the clear ground as an ink, and
    /// alpha as a fourth channel wherever the tracer unmixes. See [`native`]. Only an image
    /// with transparency takes this path; an opaque one traces as it always has.
    pub native_alpha: bool,
    /// Fast mode's front end: a histogram palette and labels, then the same planar map
    /// with every boundary point refined to its sub-pixel position, but no MDL palette,
    /// blend absorption, global boundary solve or order-first decoding (see [`fast`], whose
    /// fitter follows). A transparent image traced natively goes the same way, with opacity in
    /// its inks and no ramp pass. False is quality mode, exactly as before the flag existed.
    pub fast: bool,
    /// Blend absorption: give the anti-aliased pixels between two inks to one of them
    /// (`absorb_blend_slivers`, `reassign_blend_pixels`). On by default; off is one of the
    /// structural hypotheses the command line's `--hypotheses` traces as well, because on
    /// a sub-pixel gap between two shapes the grey pixel is the gap, not a blend.
    pub absorb_blends: bool,
    /// The boundary solve's iteration cap: `None` (default) Quality uncapped, Fast no solve;
    /// `Some(n)` either mode, at most `n` iterations per part (`boundary_opt::optimise_for`).
    pub boundary_iters: Option<usize>,
}

impl Default for ColorOptions {
    fn default() -> Self {
        Self {
            merge_distance: color::DEFAULT_MERGE_DISTANCE,
            max_colors: 64,
            gradients: true,
            native_alpha: false,
            alpha_inks: false,
            simplify_faint: false,
            deadline: None,
            boundary_ms: None,
            lossy_intake: false,
            restored: false,
            undone: false,
            codec_noise: None,
            exact_pixels: Exact::No,
            subpixel: None,
            min_region: 4,
            fast: false,
            absorb_blends: true,
            boundary_iters: None,
        }
    }
}

/// Full colour front end: palette -> labels -> planar map -> sub-pixel refinement.
pub fn trace_color(img: &Rgba, opts: &ColorOptions) -> (PlanarMap, Palette) {
    let r = trace_color_full(img, opts);
    (r.map, r.palette)
}

/// Everything the colour front end produced, including the intermediates a caller needs
/// to fit per-region fills: the label image and the estimated pixel noise.
pub struct ColorTrace {
    /// The planar map of faces and boundaries.
    pub map: PlanarMap,
    /// Each edge as the boundary solve left it, a polygon with the picture's areas; the map's own
    /// points are the same vertices moved onto the outline. Empty when the boundary was not
    /// solved.
    pub solved: Vec<boundary_opt::Solved>,
    /// What the global boundary solve did, when it ran and gained anything.
    pub boundary_opt: Option<boundary_opt::Report>,
    /// What order-first decoding did, when it ran and changed anything.
    #[cfg(feature = "research")]
    pub decode: Option<decode::Report>,
    /// Mirrors of the label map, and how the boundaries pair off under them.
    pub symmetry: symmetry::Symmetry,
    /// Boundary points the symmetry pass moved.
    pub symmetrised: usize,
    /// The recovered colour palette.
    pub palette: Palette,
    /// Per-pixel **face** id — a connected component, not a palette index.
    pub labels: Vec<u16>,
    /// Palette index for each face id.
    pub face_color: Vec<usize>,
    /// Fill model chosen for each face id.
    pub face_fill: Vec<gradient::FillFit>,
    /// One representative colour per face, as used for boundary unmixing.
    pub face_rgb: Vec<[f32; 3]>,
    /// Estimated per-channel pixel noise, in sRGB units.
    pub sigma_noise: f64,
    /// Per face, when transparency was traced natively and the face is a fade: one colour
    /// at an opacity that varies across it. Empty on the classic path.
    pub face_fade: Vec<Option<native::Fade>>,
    /// The intake's noise at its edges, on a soft colour-path intake (`evidence::with_noise`).
    pub noise: inkvec_core::noise::NoiseModel,
    /// Whether the fitted drawing is to be refitted to the pixels
    /// ([`boundary_opt::refit`]): Quality, on an intake whose pixels can be believed.
    pub refit: bool,
    /// Each face's opacity, when transparency was traced natively.
    pub face_alpha: Option<Vec<f32>>,
}

/// Full colour front end, with alpha assumed opaque. See [`trace_color_full_with_alpha`].
pub fn trace_color_full(img: &Rgba, opts: &ColorOptions) -> ColorTrace {
    trace_color_full_with_alpha(img, opts, None)
}

/// The colour path, told separately what the source's alpha was.
///
/// The caller may hand this an image that has already been matted — composited onto one
/// opaque colour, alpha set to 1 — because unmixing a boundary needs two opaque colours.
/// When it does, the stages that ask "was anything drawn here" would otherwise see a solid
/// alpha channel and answer wrongly: sliver absorption and blend reassignment both read it,
/// and it is what tells an anti-aliased rim from a face. So the true alphas come alongside.
///
/// # Dispatch
///
/// * `opts.native_alpha` and a `source_alpha` of the right length with some pixel below
///   [`native::OPAQUE`]: the native-alpha path, [`native::trace_color`] (or its Fast
///   counterpart when `opts.fast`);
/// * otherwise `opts.fast`: the Fast engine's front end ([`fast`]);
/// * otherwise the Quality pipeline below, stages 1–9 of the crate overview, then
///   `finish_color_trace_alpha` for the geometry.
///
/// # Inputs and outputs
///
/// `img` is straight RGBA in `[0, 1]`; every stage here reads it composited onto white.
/// `source_alpha`, when given, must have one value per pixel to be used; otherwise the
/// image's own alpha channel stands in where alpha is read. The returned [`ColorTrace`]
/// has one face per 4-connected region, each with its palette ink, its fitted fill and
/// its boundaries at sub-pixel positions.
///
/// # Noise
///
/// `σ` (`sigma_noise`, sRGB units per channel) is estimated once from the luminance
/// before the palette exists and is then only ever raised: on a soft intake, by
/// `regularize::residual_sigma` measured against the labels (scaled by
/// [`color::MEASURED_SIGMA_SCALE`] and capped at [`color::MEASURED_SIGMA_CAP`] levels). The
/// value the palette saw is kept as `detail_sigma` for the research carve variant.
pub fn trace_color_full_with_alpha(
    img: &Rgba,
    opts: &ColorOptions,
    source_alpha: Option<&[f32]>,
) -> ColorTrace {
    if opts.native_alpha {
        if let Some(a) = source_alpha
            .filter(|a| a.len() == img.width * img.height && a.iter().any(|&v| v < native::OPAQUE))
        {
            if opts.fast {
                return fast::trace_color_native(img, opts, a);
            }
            return native::trace_color(img, opts, a);
        }
    }
    if opts.fast {
        return fast::trace_color(img, opts, source_alpha);
    }
    let rgb = img.composited([1.0, 1.0, 1.0]);

    // Noise first: the palette needs it to judge whether two nearby modes are two inks or
    // one ink measured twice.
    let mut sigma_noise = front_end::luminance_noise(&rgb, img.width, img.height);
    let detail_sigma = sigma_noise;
    front_end::report_noise(sigma_noise);

    let min_region = opts.min_region;
    let mut sw = Stopwatch::start();
    progress::begin("palette");
    // The palette's noise guard is switched by what the raster is, what the file is and what
    // the pixels say; see `front_end::IntakeGates::measure`.
    let gates = front_end::IntakeGates::measure(&rgb, img.width, img.height, opts.lossy_intake);
    gates.report(img, opts);
    let (mut pal, mut labels, plateaus) =
        front_end::quality_palette_and_labels(img, &rgb, opts, sigma_noise, &gates, &mut sw);
    if opts.lossy_intake && research_lossy_regularize() {
        sigma_noise = front_end::lossy_regularize(&rgb, &mut labels, img, &pal, sigma_noise);
    }
    // MEASURE the noise now that there are labels to measure it against; see
    // `front_end::settle_noise`.
    sigma_noise = front_end::settle_noise(&rgb, &mut labels, img, &pal, &gates, sigma_noise);

    if let Some(a) = source_alpha {
        if opts.alpha_inks && a.len() == labels.len() {
            color::split_alpha_inks(&mut labels, &mut pal, a);
        }
    }
    sw.mark("labels");
    progress::begin("despeckle");

    despeckle(&mut labels, img.width, img.height, min_region);
    if let Some(known) = plateaus.as_ref().map(|p| p.colours.len()) {
        fast::clean_lossy_labels(&mut labels, img, &rgb, &pal, known, source_alpha);
        // It moves borders pixel by pixel, and leaves crumbs of the codec's noise behind.
        let least = fine::crumb(img.width, img.height).max(min_region);
        despeckle(&mut labels, img.width, img.height, least);
    }
    sw.mark("despeckle");
    progress::begin("blend_absorb");

    // Anti-aliased pixels between two inks are blends of those inks, but `label_image`
    // can only hand them the *nearest palette entry* - often a third colour entirely.
    // Those pixels then form thin sliver faces along every boundary, and each sliver
    // mints two junctions per couple of pixels: the boundary the fitter finally sees is
    // confetti before any curve model gets a say. Measured on `mosaic_grid6` (36 flat
    // cells): 128 faces and 368 edges, where the truth has 37 regions.
    let stages = front_end::LabelStages::new(img, &rgb, &pal, sigma_noise, opts);
    if opts.absorb_blends && !inkvec_core::env::flag("INKVEC_NO_ABSORB") {
        stages.absorb_blends(&mut labels, source_alpha, min_region);
    }
    sw.mark("blend_absorb");
    progress::begin("merge_bands");
    if let Some(path) = inkvec_core::env::path("INKVEC_DUMP_LABELS") {
        dump_labels(path.as_os_str(), &labels, &pal, img.width, img.height);
    }

    // Merge palette bands that are really one gradient, before anything downstream sees
    // them as separate regions.
    //
    // A smooth gradient has no flat regions to find, so palette extraction quantises it
    // into bands. Left alone, each band becomes its own face with its own fill — a single
    // radial gradient came back as four concentric radial gradients sharing a centre and
    // an inner stop, costing 102 parameters where the source spent 9. Merging asks
    // whether one gradient explains two adjacent bands better than two fills do, under
    // the same MDL objective used everywhere else.
    let (mut fills_by_label, mut label_ink) = stages.merge_bands(&mut labels);
    sw.mark("merge_bands");
    front_end::note_gradient_fills(&fills_by_label);
    progress::begin("carve");

    // The residual against the FITTED fill, which is the one damage signal with no codec
    // bias and no gradient confound.
    //
    // Three earlier candidates each failed on one of those two axes, measured on 218 images
    // under clean / JPEG 75 / JPEG 40 / WebP 70 / VAE:
    //   * `coverage::ringing_score` looks for Gibbs ringing, a JPEG artefact. Zero false
    //     positives on clean, but it catches 86% of JPEG, 3% of WebP and 16% of VAE.
    //   * `regularize::residual_sigma` compares pixels to a FLAT ink, so clean gradient art
    //     inflates it: a threshold catching 98% of VAE fires on 36% of clean images.
    //   * the Laplacian of that residual separated nothing at all (clean 1.12 levels, VAE
    //     0.86): at pixel scale it measures anti-aliasing, not damage.
    // What is left is to compare pixels against the model the tracer actually intends to
    // emit. A clean gradient is then explained and contributes nothing; damage of any origin
    // is not, and contributes. `FillFit.chi2` already holds exactly that, per label, and was
    // never summed. It is normalised back to display levels here so a threshold can be
    // written in units a designer would recognise.
    let fitted_residual = front_end::fitted_residual(&labels, &fills_by_label, sigma_noise);
    crate::diag!("noise", "fitted_residual={fitted_residual:.3} levels");

    // A feature the palette quantised into its surroundings — a seam, a dot, a stroke
    // end — is a cluster of pixels no fill explains. Carve it out as its own region
    // before the fitter is left to explain it with a gradient. See
    // `gradient::carve_residual_features`.
    let carved = stages.carve(
        &mut labels,
        &mut fills_by_label,
        &mut label_ink,
        (opts.lossy_intake && research_lossy_regularize()).then_some(detail_sigma),
    );
    front_end::report_carved(carved);
    if let Some(p) = &plateaus {
        p.settle(&mut labels, &mut fills_by_label, &rgb);
    }
    let size = (img.width, img.height);
    let codec = opts.codec_noise.as_deref();
    gradient::borders::shorten(&mut labels, &rgb, size, &fills_by_label, sigma_noise, codec);
    sw.mark("carve");
    progress::begin("split");

    // A face is a *connected region*, not "everywhere this colour appears".
    //
    // Assigning faces by palette index alone merges every disconnected shape of the same
    // colour into one face. That is wrong structurally — two separate shapes are two
    // objects, and an editor should be able to move one — and it silently corrupts any
    // per-face measurement. Concentric rings quantised to six palette entries put several
    // non-adjacent annuli of slightly different colour into a single "region", whose flat
    // residual was then a thousand times what noise could explain, so the fill fitter
    // dutifully explained the difference as a radial gradient. It was reporting this bug,
    // not committing one.
    let (labels, face_src) = split_components(&labels, img.width, img.height);
    sw.mark("split");

    // Each face inherits the fill of the label it came from, and a representative colour
    // for boundary unmixing: a gradient's midpoint stands in for the whole region there,
    // which is enough to locate an edge against its neighbour.
    let face_fill = front_end::face_fills(&face_src, &fills_by_label, &pal, [0.0, 0.0, 0.0]);
    // A label the merger minted (a gradient, or a flat region given its own colour) is
    // not a palette index; map it back to the entry it was cut from.
    let face_color = front_end::face_inks(&face_src, &label_ink);
    // One artist ink, one hex: flat faces of one ink whose fills differ by less than a
    // viewer could see take the colour of the ink's best-evidenced face, before the
    // boundary stages place the edges against it. See `color::snap`.
    let mut face_fill = face_fill;
    let snapped = color::snap::snap_flat_fills(
        &labels,
        img.width,
        img.height,
        &mut face_fill,
        &face_color,
        &pal,
        |_| false,
    );
    crate::diag!("fills", "snapped to their ink's colour: {snapped}");

    let ct = finish_color_trace_alpha(
        img,
        opts,
        &rgb,
        pal,
        Faces::opaque(labels, face_fill, face_color),
        sigma_noise,
        gates.soft_intake,
        &mut sw,
        None,
    );
    evidence::with_noise(ct, &rgb, gates.soft_intake, opts.lossy_intake, &mut sw)
}

/// Research entry: run the colour tracer from a caller-supplied label map.
///
/// `labels[y*w+x]` is a region id in `0..n_labels` (any value >= `n_labels` is treated as
/// unlabelled and reassigned to the nearest labelled 4-neighbour by repeated dilation; a
/// `labels` shorter than the image leaves the rest unlabelled). `img` is straight RGBA in
/// `[0, 1]`, read composited onto white. Returns a [`ColorTrace`] exactly as
/// [`trace_color_full`] does, with the palette standing for the supplied labels.
///
/// From there this is the classical path, stage for stage, differing only in where the
/// labels came from:
///
/// 1. the same noise estimate, because everything below divides by it;
/// 2. unlabelled pixels closed by dilation, then `despeckle`, as on the classical path;
/// 3. a [`Palette`] built from the supplied partition — one entry per label id, its
///    colour the per-channel median of the label's pixels, which is the statistic
///    `fit_flat` uses and carries the classical palette's meaning, "representative ink
///    colour". A label with no pixels gets a black entry of weight zero;
/// 4. when `opts.gradients`, [`gradient::merge_gradient_bands_with_ink`] and (unless
///    `INKVEC_NO_CARVE` is set) [`gradient::carve_residual_features_with_detail_noise`],
///    with the same lambda and sigma the classical path passes. These are why the fills
///    are *not* fitted per face here: the merge stage returns one fill per label, and a
///    per-face fit would re-shatter a gradient the merge stage had just reassembled;
/// 5. `split_components`, then `face_fill` / `face_color` read off `fills_by_label` /
///    `label_ink` exactly as above;
/// 6. `finish_color_trace_alpha`: saddles, planar map, sub-pixel and junction refinement, the
///    global boundary solve, decoding and symmetry.
///
/// What is *not* run: palette extraction (`extract_palette_mdl`), `label_image`, alpha-ink
/// splitting and blend absorption. Those stages exist to turn an image into a partition,
/// and a caller supplying a label map is claiming to have done that job already.
///
/// With `opts.gradients` false the fills are flat palette colours, which is what the
/// classical path's `else` branch leaves behind.
pub fn trace_color_from_labels(
    img: &Rgba,
    opts: &ColorOptions,
    labels: &[u16],
    n_labels: usize,
) -> ColorTrace {
    let (w, h) = (img.width, img.height);
    let n = w * h;
    let rgb = img.composited([1.0, 1.0, 1.0]);

    // The same noise estimate the classical path makes, for the same reason: everything
    // below that divides by sigma is measuring evidence against it.
    let sigma_noise = front_end::luminance_noise(&rgb, w, h);
    front_end::report_noise(sigma_noise);

    let mut sw = Stopwatch::start();
    progress::begin("labels_in");
    let mut labels = front_end::close_unlabelled(labels, n_labels, w, h);
    sw.mark("labels_in");
    progress::begin("despeckle");

    despeckle(&mut labels, w, h, opts.min_region);
    sw.mark("despeckle");
    progress::begin("palette");

    // One palette entry per supplied label, standing in for the one `extract_palette_mdl`
    // would have produced; see `front_end::palette_of_labels`.
    let pal = front_end::palette_of_labels(&rgb, &labels, n_labels, n);
    sw.mark("palette");
    progress::begin("merge_bands");

    // From here to `split_components` this is the classical path verbatim. A label map is
    // a statement about *where* regions are; it is not a statement that each region has
    // one flat colour, and the two MDL stages that turn quantised bands back into the
    // gradient that made them are as necessary here as they are there. Skipping them cost
    // colour accuracy on gradient-heavy emoji while inflating the path count, which is the
    // exact disease they were written for.
    let stages = front_end::LabelStages::new(img, &rgb, &pal, sigma_noise, opts);
    let (mut fills_by_label, mut label_ink) = stages.merge_bands(&mut labels);
    sw.mark("merge_bands");
    progress::begin("carve");

    // A feature the labelling quantised into its surroundings — a seam, a dot, a stroke
    // end — is a cluster of pixels no fill explains. A supplied label map swallows those
    // the same way a palette does, and more of them. No separate interior noise estimate:
    // that exists on the classical path to undo what lossy regularisation did to
    // `sigma_noise`, and nothing here raises it.
    let carved = stages.carve(&mut labels, &mut fills_by_label, &mut label_ink, None);
    front_end::report_carved(carved);
    sw.mark("carve");
    progress::begin("split");

    // A face is a connected region, exactly as on the classical path: two disconnected
    // blobs the network gave the same id are two shapes, and an editor should be able to
    // move one of them.
    let (labels, face_src) = split_components(&labels, w, h);
    sw.mark("split");

    // Each face inherits the fill of the label it came from, and the palette entry that
    // label was cut from — the same derivation as on the classical path, which is what
    // lets `merge_saddle_faces` and symmetry compare faces by ink.
    let face_fill = front_end::face_fills(&face_src, &fills_by_label, &pal, [0.0, 0.0, 0.0]);
    let face_color = front_end::face_inks(&face_src, &label_ink);

    finish_color_trace_alpha(
        img,
        opts,
        &rgb,
        pal,
        Faces::opaque(labels, face_fill, face_color),
        sigma_noise,
        opts.lossy_intake,
        &mut sw,
        None,
    )
}

/// The map of the faces before any of its points is moved. On an `exact` picture, where pixels
/// hold shapes that the labels have no pixel for, those shapes come first ([`fine::shapes`]):
/// then the map's points are already placed below the pixel, and its mirrors come with it.
/// With transparency, a face without an opacity of its own is given its ink's.
fn first_map(
    (w, h): (usize, usize),
    (exact, subpixel): (Exact, Option<Subpixel>),
    (rgb, alpha): (&[[f32; 3]], Option<&[f32]>),
    faces: &mut Faces,
    pal: &mut Palette,
) -> (PlanarMap, Option<symmetry::Symmetry>) {
    if alpha.is_some() && faces.alpha.is_none() {
        let opacity = |&c: &usize| pal.alpha.get(c).copied().unwrap_or(1.0);
        faces.alpha = Some(faces.color.iter().map(opacity).collect());
    }
    if let Some(speck) = fine::speck(exact) {
        if let Some((map, sym)) = fine::shapes((w, h), (rgb, alpha), faces, pal, (speck, subpixel))
        {
            return (map, Some(sym));
        }
    }
    (planar::build(&faces.labels, w, h, faces.color.len()), None)
}

/// Find the map's mirrors, and move its points to where `measure` says.
///
/// Symmetry is found here, on the lattice the extractor produced, where the comparison is
/// exact, and applied further down, once every stage that can break a tie has had its turn.
/// The sub-pixel refinement's measuring phase reads the same lattice map and writes nothing, so
/// the two run side by side (`rayon::join`) and the refinement is written back afterwards; each
/// computes exactly what it computed alone, since neither sees the other's output (see
/// [`planar::measure_subpixel`]). Their time is reported together as `refine_subpix`. Where
/// rayon has one thread (the WebAssembly build) `join` runs the two in turn, with no work added.
/// A small map is refined on this thread, after detection: handing it to the pool costs more
/// than it saves (see [`planar::refine_in_parallel`]).
///
/// Inspired by: Ragan-Kelley et al. 2013, "Halide: a language and compiler for optimizing
/// parallelism, locality, and recomputation in image processing pipelines", PLDI 2013, 519–530,
/// <https://doi.org/10.1145/2491956.2462176>: independent pipeline stages scheduled to run
/// concurrently. Here the schedule is written by hand for one pair of stages, not derived by a
/// compiler.
fn mirrors_and_points(
    map: &mut PlanarMap,
    faces: &Faces,
    measure: impl FnOnce(&PlanarMap) -> planar::Refined + Send,
) -> symmetry::Symmetry {
    let still = &*map;
    let detect = || symmetry::detect(still, &faces.labels, &faces.color);
    let (sym, refined) = if planar::refine_in_parallel(still) {
        rayon::join(detect, || measure(still))
    } else {
        (detect(), measure(still))
    };
    refined.apply(map);
    sym
}

/// Everything from saddle disambiguation onwards: the geometry stages, which do not care
/// how the labels were arrived at. Shared by [`trace_color_full_with_alpha`],
/// [`trace_color_from_labels`] and [`native::trace_color`], so no entry can drift from
/// another. Told the source's alpha, the sub-pixel refinement and the boundary solve unmix in
/// four channels, each face at its palette entry's opacity, so an edge between white paint
/// and the clear ground is found although over white it has no contrast at all; the opaque
/// entries pass `None` twice.
///
/// # Stages
///
/// saddles (research only) → `build_map` ([`fine::shapes`] where it finds something, else
/// [`planar::build`]) → `symmetry_detect` →
/// `refine_subpix` ([`planar::refine_subpixel_alpha`]) → `refine_junc` → `boundary_opt`
/// (skipped in Fast mode unless `opts.boundary_iters` caps it, and with `INKVEC_BOPT=0`)
/// → decode (research only) → `symmetry`
/// ([`symmetry::enforce`]). Stages 10–17 of the crate overview.
///
/// # Arguments
///
/// * `rgb`: the image composited onto white, sRGB `[0, 1]`, row-major;
/// * `pal`: the palette, moved into the result;
/// * `faces`: the **face** map (one id per 4-connected component, from
///   [`regions::split_components`]) and each face's paint. With `source_alpha`, a face
///   without an opacity of its own takes its ink's `pal.alpha`;
/// * `sigma_noise`: per-channel noise in sRGB units, which sets how far the sub-pixel
///   refinement trusts each pixel;
/// * `soft_intake`: the intake is soft or lossy (`planar::measure_subpixel`), which is also
///   when no shape is looked for below the pixel;
/// * `sw`: the caller's stopwatch, so stage timings continue in one sequence;
/// * `source_alpha`: the source's alpha per pixel, or `None` on the opaque path.
#[allow(clippy::too_many_arguments)]
pub(crate) fn finish_color_trace_alpha(
    img: &Rgba,
    opts: &ColorOptions,
    rgb: &[[f32; 3]],
    mut pal: Palette,
    mut faces: Faces,
    sigma_noise: f64,
    soft_intake: bool,
    sw: &mut Stopwatch,
    source_alpha: Option<&[f32]>,
) -> ColorTrace {
    // Four pixels meeting at one corner are the one thing the labels cannot settle on
    // their own. Ask the image, and record the answer where the map can read it. An
    // experiment (`INKVEC_SADDLE`), compiled only in a `research` build.
    #[cfg(feature = "research")]
    {
        let n_faces = faces.color.len();
        (faces.labels, faces.fill, faces.color, _) = merge_saddle_faces(
            faces.labels,
            img.width,
            img.height,
            rgb,
            &pal,
            faces.fill,
            faces.color,
            n_faces,
            sigma_noise,
        );
    }
    sw.mark("saddles");
    progress::begin("build_map");

    let size = (img.width, img.height);
    let exact = if opts.fast || soft_intake {
        Exact::No
    } else {
        opts.exact_pixels
    };
    let exact = (exact, opts.subpixel);
    let (mut map, sym) = first_map(size, exact, (rgb, source_alpha), &mut faces, &mut pal);
    sw.mark("build_map");
    progress::note(|| {
        format!(
            "{} boundaries between {} faces",
            map.edges.len(),
            map.n_labels
        )
    });
    let face_model: Vec<gradient::FillModel> = faces.fill.iter().map(|f| f.model.clone()).collect();
    let alpha_pair = source_alpha.zip(faces.alpha.as_deref());
    sw.mark("symmetry_detect");
    progress::begin("refine_subpix");
    let already_placed = sym.is_some();
    let measure = |map: &PlanarMap| {
        planar::measure_subpixel(
            map,
            rgb,
            &face_model,
            sigma_noise,
            opts.simplify_faint,
            soft_intake,
            alpha_pair,
        )
    };
    let mut sym = sym.unwrap_or_else(|| mirrors_and_points(&mut map, &faces, measure));
    sw.mark("refine_subpix");
    progress::begin("refine_junc");
    if !already_placed {
        planar::refine_junctions(&mut map);
    }
    sw.mark("refine_junc");
    progress::begin("boundary_opt");

    // Then solve the whole boundary against the image at once: every point above was
    // placed by a one-dimensional argument of its own, and a pixel's value is the area
    // each face covers in it, so neighbouring points share evidence and have to be moved
    // together. See `boundary_opt` (and `boundary_opt::optimise_for` for when it runs).
    let mut boundary_opt = boundary_opt::optimise_for(&mut map, rgb, &face_model, opts, alpha_pair);
    sw.mark("boundary_opt");
    if let Some(r) = boundary_opt.as_ref() {
        let (from, to, n) = (r.before, r.after, r.iters);
        progress::note(|| format!("energy {from:.0} to {to:.0} in {n} iterations"));
    }

    // A face too thin to own a fully covered pixel never had its colour read off the
    // image: the palette saw only blends. Its boundary was then fitted against that
    // biased colour. Fix the model order first and solve the two together. Research only.
    #[cfg(feature = "research")]
    let decode = decode::where_asked(&mut map, rgb, &mut faces, opts);
    sw.mark("decode");
    let face_rgb: Vec<[f32; 3]> = (faces.fill.iter())
        .map(|f| f.model.representative())
        .collect();

    // The label map is exactly symmetric whenever the artist's drawing was, and every
    // stage above breaks that symmetry a little by breaking ties. Put it back.
    let symmetrised = if sym.is_empty() {
        0
    } else {
        symmetry::enforce(&mut map, &mut sym)
    };
    let solved = boundary_opt::settle(
        &mut map,
        boundary_opt.as_mut(),
        (rgb, &face_model, alpha_pair),
        opts.codec_noise.as_deref(),
    );
    sw.mark("symmetry");
    ColorTrace {
        map,
        solved,
        symmetry: sym,
        symmetrised,
        boundary_opt,
        #[cfg(feature = "research")]
        decode,
        palette: pal,
        labels: faces.labels,
        face_color: faces.color,
        face_fill: faces.fill,
        face_rgb,
        sigma_noise,
        face_fade: faces.fade,
        noise: inkvec_core::noise::NoiseModel::clean(),
        refit: boundary_opt::refit::wanted(opts),
        face_alpha: faces.alpha,
    }
}

/// How far from a region's edge the carve stage ignores residual: the codec's band on a
/// lossy intake (`gradient::carve::CODEC_BAND`), nothing on a clean one.
pub(crate) fn codec_band(opts: &ColorOptions) -> usize {
    if opts.lossy_intake {
        gradient::carve::CODEC_BAND
    } else {
        0
    }
}

/// `INKVEC_LOSSY_REGULARIZE`: re-label a lossy intake with `regularize::labels`, an
/// experiment never switched on by default. Research builds only.
fn research_lossy_regularize() -> bool {
    cfg!(feature = "research") && inkvec_core::env::flag("INKVEC_LOSSY_REGULARIZE")
}

/// Stopwatch for logging wall-clock timing across tracing stages.
///
/// Each [`Stopwatch::mark`] closes one stage: it reports the milliseconds since the
/// previous mark to stderr when `INKVEC_TIMING` is set, to the thread's stage sink
/// ([`with_stage_sink`]) and to the progress log, and then restarts the clock.
pub struct Stopwatch {
    on: bool,
    t: clock::Instant,
}

/// A sink for stage boundaries: the stage's name, and how long it took in milliseconds.
type StageSink = std::rc::Rc<dyn Fn(&str, f64)>;

thread_local! {
    /// The sink installed on this thread by [`with_stage_sink`], if any.
    static STAGE_SINK: std::cell::RefCell<Option<StageSink>> =
        const { std::cell::RefCell::new(None) };
}

/// Run `f` with `sink` receiving every stage boundary the pipeline passes on this thread,
/// as a stage name and the milliseconds that stage took.
///
/// This is the seam an embedder needs to show a trace *as it happens* rather than after
/// it. A trace of a real logo takes about a second, and an interface has to spend that
/// second saying something true; without this the alternatives are a bare spinner or a
/// fabricated sequence of stages, and neither is worth offering.
///
/// The names are the pipeline's own internal stage names (`palette`, `carve`,
/// `boundary_opt`, `fit_dp`, ...), which is what makes them worth reporting: they are the
/// real boundaries rather than a display schedule. They are **not** a stable interface —
/// stages get added, split and renamed as the pipeline changes — so a caller must treat an
/// unrecognised name as "some stage" and must not assume a fixed set, count or order.
///
/// Thread-local by design. The pipeline marks stages on the thread that drives it and does
/// its parallel work below that level, so a caller tracing several images at once (a batch
/// queue on a rayon pool) gets each image's stages on its own thread with no interleaving.
/// Nothing is reported from rayon's workers.
///
/// The sink runs on the pipeline's thread, in the middle of a trace. It should hand the
/// value off and return, and it must not call back into the tracer.
///
/// ```
/// use std::{cell::RefCell, rc::Rc};
///
/// let seen = Rc::new(RefCell::new(Vec::new()));
/// let sink = Rc::clone(&seen);
/// inkvec_trace::with_stage_sink(
///     move |name, _ms| sink.borrow_mut().push(name.to_string()),
///     || inkvec_trace::Stopwatch::start().mark("palette"),
/// );
/// assert_eq!(*seen.borrow(), ["palette"]);
/// ```
pub fn with_stage_sink<R>(sink: impl Fn(&str, f64) + 'static, f: impl FnOnce() -> R) -> R {
    /// Puts back whatever sink was installed before, on every path out of the call —
    /// including a panic inside `f`, which would otherwise leave a stale sink behind on a
    /// thread that goes on to be reused.
    struct Restore(Option<StageSink>);
    impl Drop for Restore {
        fn drop(&mut self) {
            STAGE_SINK.with(|s| *s.borrow_mut() = self.0.take());
        }
    }

    let installed: StageSink = std::rc::Rc::new(sink);
    let _guard = Restore(STAGE_SINK.with(|s| s.borrow_mut().replace(installed)));
    f()
}

impl Stopwatch {
    /// Start a stopwatch, enabled if the `INKVEC_TIMING` environment variable is set.
    pub fn start() -> Self {
        Self {
            on: inkvec_core::env::flag("INKVEC_TIMING"),
            t: clock::Instant::now(),
        }
    }

    /// Log elapsed time since previous mark and reset the baseline.
    ///
    /// Also reports the boundary to the sink [`with_stage_sink`] installed on this
    /// thread, if there is one. With no sink and no `INKVEC_TIMING` this is a thread-local
    /// read and a clock sample, which is what it already was.
    pub fn mark(&mut self, name: &str) {
        let ms = self.t.elapsed().as_secs_f64() * 1e3;
        if self.on {
            eprintln!("  [t] {name:<16} {ms:>9.1} ms");
        }
        // Cloned out of the cell before being called, so a sink that somehow reached back
        // into this thread would not find the RefCell already borrowed.
        let sink = STAGE_SINK.with(|s| s.borrow().clone());
        if let Some(sink) = sink {
            sink(name, ms);
        }
        // The live log's copy of the same boundary, and a cancellation point: a stage
        // boundary is always a safe place to stop. See `inkvec_core::progress`.
        progress::end(name, ms);
        self.t = clock::Instant::now();
    }
}

#[cfg(test)]
mod stage_sink_tests {
    use super::{with_stage_sink, Stopwatch};
    use std::{cell::RefCell, rc::Rc};

    /// The stage names a recording sink has seen, in order.
    type Seen = Rc<RefCell<Vec<String>>>;

    fn recorder() -> (Seen, impl Fn(&str, f64) + 'static) {
        let seen = Rc::new(RefCell::new(Vec::new()));
        let sink = Rc::clone(&seen);
        (seen, move |n: &str, _ms: f64| {
            sink.borrow_mut().push(n.to_string())
        })
    }

    #[test]
    fn marks_reach_the_installed_sink() {
        let (seen, sink) = recorder();
        with_stage_sink(sink, || {
            let mut sw = Stopwatch::start();
            sw.mark("palette");
            sw.mark("carve");
        });
        assert_eq!(*seen.borrow(), ["palette", "carve"]);
    }

    #[test]
    fn a_stage_is_timed_from_the_previous_mark() {
        let elapsed = Rc::new(RefCell::new(0.0f64));
        let sink = Rc::clone(&elapsed);
        with_stage_sink(
            move |_, ms| *sink.borrow_mut() = ms,
            || {
                let mut sw = Stopwatch::start();
                std::thread::sleep(std::time::Duration::from_millis(12));
                sw.mark("slow");
            },
        );
        assert!(*elapsed.borrow() >= 10.0, "{}", elapsed.borrow());
    }

    #[test]
    fn no_sink_installed_is_a_no_op() {
        Stopwatch::start().mark("palette");
    }

    #[test]
    fn the_previous_sink_is_restored_afterwards() {
        let (outer_seen, outer_sink) = recorder();
        with_stage_sink(outer_sink, || {
            let (inner_seen, inner_sink) = recorder();
            with_stage_sink(inner_sink, || Stopwatch::start().mark("nested"));
            assert_eq!(*inner_seen.borrow(), ["nested"]);
            Stopwatch::start().mark("after");
        });
        assert_eq!(*outer_seen.borrow(), ["after"]);
    }

    #[test]
    fn a_panic_does_not_leave_a_sink_behind() {
        let (seen, sink) = recorder();
        let boom = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            with_stage_sink(sink, || panic!("inside the trace"))
        }));
        assert!(boom.is_err());
        Stopwatch::start().mark("afterwards");
        assert!(seen.borrow().is_empty());
    }

    #[test]
    fn a_sink_on_one_thread_does_not_see_another_threads_stages() {
        let (seen, sink) = recorder();
        with_stage_sink(sink, || {
            std::thread::scope(|s| {
                s.spawn(|| Stopwatch::start().mark("elsewhere"));
            });
            Stopwatch::start().mark("here");
        });
        assert_eq!(*seen.borrow(), ["here"]);
    }
}

#[cfg(test)]
mod from_labels_tests {
    use super::*;

    /// A black square on white, labelled by hand, must come back as two faces whose fills
    /// were read off the image -- the caller supplies the partition, never the colours.
    #[test]
    fn a_supplied_label_map_traces_two_faces_and_fits_their_fills() {
        let (w, h) = (32usize, 32usize);
        let mut img = Rgba {
            width: w,
            height: h,
            data: vec![1.0; w * h * 4],
        };
        let mut labels = vec![0u16; w * h];
        for y in 10..22 {
            for x in 10..22 {
                for c in 0..3 {
                    img.data[(y * w + x) * 4 + c] = 0.0;
                }
                labels[y * w + x] = 1;
            }
        }

        let t = trace_color_from_labels(&img, &ColorOptions::default(), &labels, 2);

        assert_eq!(t.face_fill.len(), 2, "one fill per connected face");
        assert_eq!(t.palette.len(), 2);
        assert_eq!(t.face_color, vec![0, 1]);
        assert!(!t.map.edges.is_empty(), "the square has a boundary");

        let mut reps: Vec<[f32; 3]> = t
            .face_fill
            .iter()
            .map(|f| f.model.representative())
            .collect();
        reps.sort_by(|a, b| a[0].partial_cmp(&b[0]).unwrap());
        let (dark, light) = (reps[0], reps[1]);
        for c in 0..3 {
            assert!(dark[c] < 0.05, "the square's fill is black, got {dark:?}");
            assert!(
                (light[c] - 1.0).abs() < 0.05,
                "the ground's fill is white, got {light:?}"
            );
        }
    }

    /// Unlabelled pixels are filled in from their neighbours rather than becoming a face
    /// of their own, and an entirely unlabelled image is one face.
    ///
    /// The image is flat, so nothing is drawn where the hole was: what comes back measures
    /// the dilation and only the dilation. A hole punched over artwork is the next test.
    #[test]
    fn unlabelled_pixels_are_dilated_away() {
        let (w, h) = (24usize, 24usize);
        let img = Rgba {
            width: w,
            height: h,
            data: vec![1.0; w * h * 4],
        };
        // Everything outside the square is labelled; the square itself is left blank.
        let mut labels = vec![0u16; w * h];
        for y in 8..16 {
            for x in 8..16 {
                labels[y * w + x] = u16::MAX;
            }
        }
        let t = trace_color_from_labels(&img, &ColorOptions::default(), &labels, 1);
        assert_eq!(t.face_fill.len(), 1, "the hole closed into the ground");
        assert!(t.labels.iter().all(|&l| l == 0));

        let all_blank = vec![u16::MAX; w * h];
        let t = trace_color_from_labels(&img, &ColorOptions::default(), &all_blank, 4);
        assert_eq!(t.face_fill.len(), 1);
    }

    /// A feature the supplied labelling swallowed is carved back out, exactly as on the
    /// classical path: `carve_residual_features` runs here too, and a black square inside
    /// a region called white is the cluster of pixels no fill explains that it looks for.
    #[test]
    fn a_swallowed_feature_is_carved_back_out() {
        let (w, h) = (24usize, 24usize);
        let mut img = Rgba {
            width: w,
            height: h,
            data: vec![1.0; w * h * 4],
        };
        for y in 8..16 {
            for x in 8..16 {
                for c in 0..3 {
                    img.data[(y * w + x) * 4 + c] = 0.0;
                }
            }
        }
        // One label for the whole image: the caller claims there is nothing here.
        let labels = vec![0u16; w * h];
        let t = trace_color_from_labels(&img, &ColorOptions::default(), &labels, 1);
        assert_eq!(t.face_fill.len(), 2, "the square is a region of its own");
        let reps: Vec<[f32; 3]> = t
            .face_fill
            .iter()
            .map(|f| f.model.representative())
            .collect();
        assert!(
            reps.iter().any(|c| c.iter().all(|&v| v < 0.05)),
            "one of the fills is the square's black, got {reps:?}"
        );
    }
}
