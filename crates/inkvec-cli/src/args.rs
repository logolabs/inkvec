//! The command line: what the tool accepts, and what it means.
//!
//! One struct of settled options, one help text, one parser. Every default lives in
//! [`Args::default`] so that the library entry points can be driven without a command
//! line at all: the `inkvec` crate's `Options` (and through it the WASM build and the
//! language bindings) starts from these defaults, and Inkvec Studio builds its own `Args`
//! (`studio/core/src/options.rs`).
//!
//! This is the front of the pipeline, before any pixel is read. `lib.rs` calls
//! [`parse_args`] from `run` for the `inkvec` binary and prints [`usage`] on an error; every
//! later stage reads the resulting [`Args`] and nothing else. [`parse_color_groups`] is
//! public on its own so other front ends can read the `--merge-colors` syntax too.
//!
//! Units, where a field has one: lengths and areas in px of the raster being traced, colour
//! distances in OKLab, angles in degrees.

use std::path::PathBuf;

/// Which engine traces the image.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TraceMode {
    /// The full engine: global boundary solve, multi-model curve fit, gradient recovery,
    /// ring repair and shape harmonization. The default.
    #[default]
    Quality,
    /// A Potrace-class fit on the same palette, planar map and emitter: flat fills, several
    /// times faster. See `inkvec_trace::fast`.
    Fast,
    /// Fast, plus the global boundary solve stopped after a few iterations and the fitter's
    /// tolerances a quarter finer: between the two in time and fidelity, on rasters up to
    /// `fast::BALANCED_MAX_SIDE` on their longer side; larger ones take Fast's path, where
    /// the extra stages measured no gain. Opt-in. See `crate::fast`.
    Balanced,
}

impl TraceMode {
    /// The mode's name, as `--mode` and the options JSON spell it.
    pub fn name(self) -> &'static str {
        match self {
            TraceMode::Quality => "quality",
            TraceMode::Fast => "fast",
            TraceMode::Balanced => "balanced",
        }
    }

    /// Whether this mode runs the Fast engine's front end and fitter: `fast` and `balanced`.
    pub fn fast_engine(self) -> bool {
        matches!(self, TraceMode::Fast | TraceMode::Balanced)
    }
}

impl std::str::FromStr for TraceMode {
    type Err = String;

    /// `quality`, `fast` or `balanced`, ignoring case and surrounding spaces; anything else
    /// is an error that names the three accepted values.
    fn from_str(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "quality" => Ok(TraceMode::Quality),
            "fast" => Ok(TraceMode::Fast),
            "balanced" => Ok(TraceMode::Balanced),
            _ => Err(format!(
                "unknown mode {s:?}; want quality, fast or balanced"
            )),
        }
    }
}

/// Settled command line options, driving the library whether or not there was an
/// actual command line.
#[derive(Clone, Debug)]
pub struct Args {
    /// Path to the input raster.
    pub input: PathBuf,
    /// Output SVG path. Defaults to alongside the input.
    pub output: Option<PathBuf>,
    /// Chord tolerance, in standard deviations of the measurement uncertainty.
    pub tau: f64,
    /// The positional precision, in pixels, that a coordinate is priced at: it sets the MDL
    /// cost of one coordinate as `lambda = ln(extent / precision)` nats, with `extent` the
    /// traced raster's longer side in px. It does not set the digits the emitter writes,
    /// which are fixed at two decimals (`EMIT_DECIMALS`).
    pub precision: f64,
    /// Discard features below this area, in px².
    pub min_area: f64,
    /// Transparent margin around the output, as a fraction of the larger side; the
    /// viewBox grows, the geometry does not move.
    pub margin: f64,
    /// Scale the fit tolerances (sigma, precision, lambda) with the raster so a
    /// 512-px logo gets the parameter count of a 128-px one.
    pub content_units: bool,
    /// Inputs larger than this on their longer side are traced at this size and the
    /// SVG is written at the original size, in pixels. 0 means no cap.
    pub max_dim: usize,
    /// Advisory wall-clock budget, in seconds. 0 means no budget.
    pub time_budget: f64,
    /// Exit with status 2 on input that has nothing to trace (a single flat
    /// colour), instead of writing the flat SVG and printing a warning.
    pub strict: bool,
    /// Knock the background out: the face that covers the whole canvas is not
    /// painted, so the artwork sits on transparency.
    pub no_background: bool,
    /// Keep a nearest-neighbour upscale as it is instead of undoing it.
    pub no_unblock: bool,
    /// Trace a resampled or blurred input as it arrived, instead of reducing it to the
    /// detail it carries first (the intake's `soft_intake`).
    pub no_soft_intake: bool,
    /// Spend fewer coordinates on boundaries that are barely visible.
    pub simplify_faint: bool,
    /// Recover translucent layers: one shape at one opacity seen against several grounds.
    pub layers: bool,
    /// Punch the faces the source drew transparent out of the faces above them, so the
    /// SVG carries the input's holes instead of painting them.
    pub cutout: bool,
    /// Trace transparency natively: inks carry an opacity, the clear ground is an ink, and
    /// alpha is a fourth channel wherever the tracer unmixes. Implies `cutout`'s output.
    /// An opaque input traces exactly as without it. On by default; `--no-native-alpha` (or
    /// `INKVEC_NATIVE_ALPHA=0`) goes back to compositing onto a matte first.
    pub native_alpha: bool,
    /// No ids or groups, no trailing zeros, and the path data rewritten in the fewest bytes
    /// (see `post::compact_paths`). Same geometry, nothing rounded, typically about a twelfth
    /// smaller.
    pub minify: bool,
    /// Post-fit passes that trade parameters for structure an artist can edit:
    /// G1-smooth joins, axis-aligned and equal-length handles, aligned nodes, and
    /// self-symmetric rings locked into exact mirrors. Fidelity stays within the
    /// same tolerance; only structure and parameters move.
    pub editability: bool,
    /// Two-tone output (the Potrace-comparable mode).
    pub bilevel: bool,
    /// Paint every ink that is not the ground black, on a white ground -- or on
    /// transparency with `no_background`. Applied to the finished colour trace, so the
    /// edges are the colour trace's own. See `crate::mono`.
    pub monochrome: bool,
    /// Skip gradient fitting entirely and fill flat.
    pub no_gradients: bool,
    /// Skip the self-crossing ring repair pass that runs after fitting.
    pub no_repair: bool,
    /// OKLab distance below which two colours are treated as one ink.
    pub merge_distance: f32,
    /// Maximum palette size.
    pub max_colors: usize,
    /// Colours to draw as one: each group's inks become one ink before tracing, so the
    /// shapes between them join. See [`inkvec_trace::regroup`].
    pub merge_colors: Vec<inkvec_trace::regroup::InkGroup>,
    /// Only write the file; suppress other output. On in [`Args::default`], because a
    /// library caller wants silence; the command-line parser turns it off unless `-q` is
    /// given.
    pub quiet: bool,
    /// Treat the intake as lossily compressed, so the palette's noise guard runs even
    /// though the edges are sharp. `Auto` reads the container: JPEG and lossy WebP are
    /// lossy, PNG/GIF/BMP/TIFF are not. Set it `On` for a PNG that was once a JPEG --
    /// a re-saved screenshot, an export from a chat app -- where the file no longer
    /// admits what was done to it.
    pub lossy: inkvec_sr::Mode,
    /// True when the caller explicitly passed `--lossy` on the command line (so an automatic
    /// intake gate respects an explicit `--lossy off`).
    pub lossy_explicit: bool,
    /// Trained forensic intake gate (`SpecPhaseIntakeNet v2`): scores 16 native-resolution
    /// `64x64` patches to distinguish clean vector renders from JPEG/WebP/VAE/blur/dither
    /// inputs (even when re-saved as PNG), steering `--lossy auto` and `--restore auto`
    /// without a probe trace. `None` defaults to `Auto` in Quality mode when compiled with
    /// `restore-model` and weights are present, else `Off`.
    pub intake_gate: Option<inkvec_restore::Mode>,
    /// Explicit path to `intake_gate_v2.onnx`; falls back to `INKVEC_INTAKE_GATE_ONNX`,
    /// beside the executable, or `crates/inkvec-restore/models/intake_gate_v2.onnx`.
    pub intake_gate_weights: Option<PathBuf>,
    /// Use the trained neural node placer (`node_placer_v2.onnx`) to propose artist-style
    /// anchor placement and tangents on each boundary, refitted analytically and strictly
    /// guarded by exact two-sided MDL + max-deviation against the baseline fit.
    pub node_placer: bool,
    /// Explicit path to `node_placer_v2.onnx`; falls back to `INKVEC_NODE_PLACER_ONNX`,
    /// beside the executable, or `crates/inkvec-restore/models/node_placer_v2.onnx`.
    pub node_placer_weights: Option<PathBuf>,
    /// Set by the restorer pre-pass, never on the command line: the raster being traced came
    /// out of the restorer, so the codec damage `lossy` stands for is gone (see
    /// `inkvec_trace::ColorOptions::restored`).
    pub restored: bool,
    /// Whether to run the super-resolution pre-pass before tracing: never, always,
    /// or `Auto` to trace, measure the fit, and clean and retrace only if the trace
    /// disagrees with the input where it claims to be flat.
    pub sr: inkvec_sr::Mode,
    /// Interior residual above which `Auto` cleans.
    pub sr_threshold: f64,
    /// Output scale before tracing, relative to the input.
    pub sr_scale: usize,
    /// Skip putting flat colours back on the source's values after upscaling.
    pub sr_no_recolour: bool,
    /// Upscale with an external command instead of the packaged Python pre-pass. `{in}`
    /// and `{out}` are replaced with PNG paths; the command must write an image four times
    /// larger, as the help text says: `build_upscaler` in `lib.rs` gives an external command
    /// a fixed scale of 4, whatever `sr_scale` is.
    pub sr_command: Option<String>,
    /// The trained restorer: removes JPEG, WebP and decoder damage at the input's own size
    /// before tracing. `None` is the mode's default ([`Args::restore_mode`]): `Auto` in
    /// Quality mode when this build can restore (the network compiled in, or
    /// `restore_command`), `Off` otherwise. `Auto` with no restorer to run traces directly
    /// and says so in the stats; `On` is an error then.
    pub restore: Option<inkvec_restore::Mode>,
    /// Interior residual above which `Auto` restores.
    pub restore_threshold: f64,
    /// The built-in restorer's network: an `.onnx` export (ONNX Runtime) or Burn `.bpk`
    /// weights. Falls back to `INKVEC_RESTORE_ONNX` / `INKVEC_RESTORE_WEIGHTS`.
    pub restore_weights: Option<PathBuf>,
    /// Restore with an external command instead of the built-in network. `{in}`
    /// and `{out}` are replaced with PNG paths; the command must write a
    /// same-size image.
    pub restore_command: Option<String>,
    /// Also write each boundary's confidence band (`k` sigma either side) to this file,
    /// an SVG that overlays the trace.
    pub uncertainty: Option<PathBuf>,
    /// Width of the confidence bands, in sigmas.
    pub uncertainty_k: f64,
    /// Resample an oversampled input before tracing.
    pub intake_scale: bool,
    /// Emit line art as strokes -- one path and one width -- instead of as filled
    /// outlines. Declines silently on anything else.
    pub strokes: bool,
    /// Detect faces of the colour trace that were drawn as strokes -- a centreline and
    /// one width, round or butt caps, round or miter joins -- and write each as a stroked
    /// path where that is the shorter description of its boundary. Quality mode only; on
    /// by default (`--no-detect-strokes` turns it off).
    pub detect_strokes: bool,
    /// Least share of the input's ink the strokes must actually draw, in [0, 1],
    /// or the drawing falls back to outlines.
    pub stroke_balance: f64,
    /// Iterations of centreline refinement against the measured coverage, after
    /// stroke recovery. 0 skips it.
    pub stroke_refine: usize,
    /// Residual, per stroke against its own region, above which a stroke falls
    /// back to an outline.
    pub stroke_residual: f64,
    /// Research: a global multiplier on the MDL cost of a parameter. Above 1.0 the fit is
    /// plainer and cheaper, below it more detailed. 1.0 leaves every fit exactly as it is.
    pub lambda_scale: f64,
    /// What one Bézier segment costs the MDL objective, in parameters. A line costs two.
    /// The default, 6, is why traced output is far less curved than hand-drawn artwork; a
    /// lower price buys more curves and fewer straight segments, at some cost in file size.
    /// `None` leaves the fit's own price (6, or `INKVEC_PARAMS_CUBIC`) exactly as it is.
    pub bezier_cost: Option<f64>,
    /// The turn at a join, in degrees, that is charged as a full corner. `None` leaves the
    /// fit's own angle (10, or `INKVEC_G1_BREAK`) exactly as it is.
    pub corner_angle: Option<f64>,
    /// Detect and regularize repeating glyphs/shapes via affine moment normalization.
    pub harmonize: bool,
    /// Threshold IoU for shape equivalence [default: 0.92].
    pub harmonize_threshold: f64,
    /// Emit harmonized shapes as SVG `<defs>` and `<use>` instances.
    pub use_symbols: bool,
    /// Also trace the structural alternatives (blend absorption off, a matte instead of
    /// native alpha, a tighter merge distance) and keep the trace with the shortest
    /// description length against the input (see `crate::select`). Off by default: up to
    /// four traces.
    pub hypotheses: bool,
    /// Give anti-aliased pixels between two inks to one of them (the colour tracer's blend
    /// absorption). Always on from the command line; `crate::select` turns it off for one
    /// of its hypotheses.
    pub absorb_blends: bool,
    /// Quality (the default), fast or balanced. Fast and balanced ignore the options that only
    /// steer quality stages, and say so in the report.
    pub mode: TraceMode,
}

impl Args {
    /// The restorer pre-pass's mode: `restore` when it was given, else the mode's default,
    /// `Auto` in Quality mode when this build can restore (a network compiled in, or a
    /// `restore_command`) and `Off` otherwise. Fast and balanced keep `Off` unless asked: a
    /// restore costs seconds, and their point is speed. A build that cannot restore resolves
    /// to `Off` rather than to an `Auto` with nothing to run, so it traces exactly as
    /// `--restore off` does, stats included.
    pub fn restore_mode(&self) -> inkvec_restore::Mode {
        let can_restore = cfg!(any(
            feature = "restore-model",
            feature = "restore-burn",
            feature = "restore-wgpu"
        )) || self.restore_command.is_some();
        match self.restore {
            Some(m) => m,
            None if self.mode == TraceMode::Quality && can_restore => inkvec_restore::Mode::Auto,
            None => inkvec_restore::Mode::Off,
        }
    }
    /// The forensic intake gate's mode: `intake_gate` when given, else `Auto` in Quality
    /// mode when this build has ONNX Runtime (`restore-model`) and `Off` otherwise.
    pub fn intake_gate_mode(&self) -> inkvec_restore::Mode {
        let can_gate = cfg!(feature = "restore-model");
        match self.intake_gate {
            Some(m) => m,
            None if self.mode == TraceMode::Quality && can_gate => inkvec_restore::Mode::Auto,
            None => inkvec_restore::Mode::Off,
        }
    }
}

impl Default for Args {
    /// Every default in one place, as the library and every front end see them. `quiet`
    /// is on (the parser turns it off for a terminal), and `native_alpha` is the one value
    /// read from the environment, so a test that checks it has to allow for
    /// `INKVEC_NATIVE_ALPHA` being set.
    fn default() -> Self {
        Self {
            input: PathBuf::new(),
            output: None,
            tau: 2.0,
            precision: 0.1,
            min_area: 2.0,
            margin: 0.0,
            content_units: false,
            max_dim: 2048,
            time_budget: 0.0,
            strict: false,
            no_background: false,
            no_unblock: false,
            no_soft_intake: false,
            simplify_faint: false,
            layers: false,
            cutout: false,
            // `INKVEC_NATIVE_ALPHA=0` restores the old compositing path for comparison.
            native_alpha: inkvec_core::env::switch("INKVEC_NATIVE_ALPHA", true),
            minify: false,
            editability: false,
            bilevel: false,
            monochrome: false,
            no_gradients: false,
            no_repair: false,
            merge_distance: inkvec_trace::color::DEFAULT_MERGE_DISTANCE,
            max_colors: 64,
            merge_colors: Vec::new(),
            quiet: true,
            lossy: inkvec_sr::Mode::Auto,
            lossy_explicit: false,
            intake_gate: None,
            intake_gate_weights: None,
            node_placer: false,
            node_placer_weights: None,
            restored: false,
            sr: inkvec_sr::Mode::Off,
            sr_threshold: inkvec_sr::detect::DEGRADED_RESIDUAL,
            sr_scale: 2,
            sr_no_recolour: false,
            sr_command: None,
            restore: None,
            restore_threshold: inkvec_sr::detect::DEGRADED_RESIDUAL,
            restore_weights: None,
            uncertainty: None,
            uncertainty_k: 2.0,
            restore_command: None,
            intake_scale: false,
            strokes: false,
            detect_strokes: true,
            stroke_balance: 0.85,
            stroke_refine: 0,
            // Per stroke against its own region. Dominant cap and join mismatch
            // across multi-stroke drawings means residual alone does not separate
            // good strokes from bad; defaulted to 1.0 (past anything it would refuse)
            // so stroke recovery relies on the area-explained and ink-balance tests.
            stroke_residual: 1.0,
            lambda_scale: 1.0,
            bezier_cost: None,
            corner_angle: None,
            harmonize: true,
            harmonize_threshold: 0.92,
            use_symbols: false,
            hypotheses: false,
            absorb_blends: true,
            mode: TraceMode::Quality,
        }
    }
}

/// The help text.
///
/// Returns an owned `String`, not a literal, so a default it quotes can be filled in from
/// the constant that actually supplies it. `--merge` is why this changed: the help said
/// `0.055` while the compiled default was `DEFAULT_MERGE_DISTANCE = 0.035`, and nothing
/// could notice the two had drifted apart. A number the reader will act on should be
/// printed from the thing it describes rather than copied next to it.
///
/// A plain `replace` rather than `format!`: the text is full of literal braces that
/// `format!` would demand be doubled, and doubling a hundred of them to interpolate one
/// value is a worse trade than a single substitution.
pub(crate) fn usage() -> String {
    USAGE_TEMPLATE.replace(
        "{merge_default}",
        &inkvec_trace::color::DEFAULT_MERGE_DISTANCE.to_string(),
    )
}

/// The text [`usage`] prints, with `{merge_default}` still to fill in.
const USAGE_TEMPLATE: &str = "\
inkvec — raster to vector (bilevel)

USAGE:
    inkvec <input.(png|jpg|webp|gif|bmp|tif)> [-o <output.svg>] [OPTIONS]

OPTIONS:
    -o, --output <path>     Output SVG (default: alongside the input)
        --mode <mode>       quality  the full engine: best fidelity, fewest parameters
                                     (default)
                            fast     a Potrace-class fit on the same palette and
                                     planar map, with flat fills: several times
                                     faster, a little less faithful. Options that only
                                     steer quality stages are ignored and listed
                            balanced fast, plus 8 iterations of the boundary
                                     solve and a fit a quarter finer: about 38%
                                     closer to the artist's file than fast at
                                     128 px and 19% at 512 px, for 2.4-3.3x fast's
                                     engine time, with as many parameters.
                                     Inputs over 1024 px on the longer side trace
                                     as fast, where the extra steps buy little.
                                     Ignores the same options as fast
        --tau <f>           Chord tolerance in standard deviations   [default: 2.0]
        --precision <f>     Sets the MDL cost of a coordinate: lambda = ln(extent/precision).
                            It does not set the digits the emitter writes; output
                            coordinates are fixed at 2 decimals        [default: 0.1]
        --min-area <f>      Discard features below this area, in px^2  [default: 2.0]
        --margin <f>        Transparent margin around the output, as a fraction of the
                            larger side; the viewBox grows, the geometry does not move
        --max-dim <px>      Inputs larger than this on their longer side are traced at
                            this size and the SVG is written at the original size.
                            Trace time grows with the pixel count; 2048 keeps a
                            typical logo under a few seconds. 0 means no cap
                                                                   [default: 2048]
        --time-budget <s>   Advisory wall-clock budget. Gradient-band merging stops at
                            60% of it, checked between fits, and Quality's boundary
                            solve gets 25%; the output is still a correct trace, with more
                            fills or a less polished outline. The palette and the
                            writer do not read it. A nonzero budget makes the output
                            depend on the machine; 0 means no budget and a reproducible
                            output. Either way the merge is also bounded by a work cap
                            set by the pixel count                     [default: 0]
        --uncertainty <file>
                            Also write where each traced boundary could be: an SVG
                            that overlays the trace, every boundary a band k sigma
                            either side of it, measured from the pixels (colour
                            images)
        --uncertainty-k <k> Band width in sigmas; 2 holds the true edge about 95%
                            of the time                                [default: 2]
        --strict            Exit with status 2 on input that has nothing to trace
                            (a single flat colour). Without it the flat SVG is
                            written and a warning is printed
        --no-background     Knock the background out: the face that covers the whole
                            canvas is not painted, so the artwork sits on transparency
        --layers            Recover a translucent shape seen against several grounds --
                            three overlapping circles at 85% rather than five flat patches.
                            The faces under it are repainted with the ground and the layer
                            is composited over them, so the image is unchanged and the
                            document says what was drawn. Off by default: it adds a path
                            rather than removing any until the ground pieces it reunites
                            are merged, and it fires on about one real icon in twenty
        --simplify-faint    Spend fewer coordinates where the two inks meeting at a
                            boundary are close in colour. The error a viewer sees is the
                            position error times the contrast across it, so at a tenth of
                            the contrast a coordinate buys a tenth of the visible accuracy.
                            Off by default: on the 246-icon screen set, which is
                            high-contrast art, it saves 0.3% of the parameters and costs
                            0.2% of the colour error
        --no-unblock        Trace a nearest-neighbour upscale as it arrived. By default
                            an input that repeats each pixel of a smaller raster over a
                            cell -- any factor of 2 or more, whole or not -- is taken back
                            to that raster first (the inverse is exact, checked bit for
                            bit), and the SVG is still written at the size that came in.
                            Without it a 96-px logo blown up to 768 traces its pixel
                            boundaries: 13 inks instead of 3, and 1568 straight lines
                            walking round the corners
        --no-soft-intake    Trace a resampled or blurred input as it arrived. By default
                            (in quality mode) an input whose every strong edge is wider
                            than a native render makes one (a bicubic or Lanczos upscale of
                            3x or more, a blur) is area-reduced to the detail it carries --
                            by the upscale factor the edges imply, never so far that its
                            thinnest strokes drop under 3 px -- and the SVG is still
                            written at the size that came in. Native renders, 2x upscales
                            and sharp art with a soft glow or shadow are never reduced
        --cutout            Carry the input's transparency into the output. A face the
                            source drew transparent becomes a hole in the faces above it
                            rather than a patch of white; one drawn at a single opacity
                            comes back with `fill-opacity` and its own colour; and the
                            matte the image is traced against is chosen so that white
                            artwork on a transparent ground survives at all. Only matters
                            with --no-native-alpha: native tracing (the default) already
                            carries the transparency out
        --no-native-alpha   Composite a transparent input onto a matte before tracing, as
                            releases up to 0.1.3 did, instead of tracing its transparency
                            natively. Native (the default) gives every ink an opacity and
                            the transparent ground an ink of its own: holes stay holes,
                            glows and shadows stay translucent, and a fade is one gradient
                            of colour and opacity. An opaque input traces the same either
                            way
        --minify            No ids or groups, and the path data written in the fewest
                            bytes: relative commands where they are shorter, repeated
                            letters and needless separators dropped, H/V/S where they say
                            the same thing. Nothing is rounded and nothing moves -- the
                            same picture, pixel for pixel, about a third smaller
        --editability       Post-fit passes for artists: G1-smooth joins, axis-aligned
                            and equal-length handles, aligned nodes, and self-symmetric
                            rings locked into exact mirrors. Every pass is guarded to the
                            same fidelity tolerance; parameters move so structure can too
        --content-units     Scale the fit tolerances (sigma, precision, lambda) with the
                            raster so a 512-px logo gets the parameter count of a 128-px
                            one, by its measured pixels per unit of detail. Off by
                            default: it trades fidelity for parsimony.
        --colors <n>        Maximum palette size                     [default: 64]
        --merge <f>         OKLab distance below which two colours are one ink [default: {merge_default}]
        --merge-colors <groups>
                            Draw several fills as one, so the shapes between them join:
                            '#c0392b,#e74c3c;#2c3e50,#34495e' merges each ;-separated
                            group into its most-used fill, '#aaa,#bbb=#ff0000' into the
                            colour after =. A gradient is its stops joined by >, and
                            '#f00>#00f,#0a0=@1' continues that gradient over the green.
                            Colours are matched to the nearest ink
        --monochrome        Black artwork on a white ground: every colour that is not
                            the background is painted pure black, and the background
                            and everything the background colour shows through (the
                            counters of letters) is white. With --no-background the
                            ground is transparent instead, so counters are real holes.
                            The edges are the colour trace's own, so a light ink on
                            white (yellow) is kept and no pale fringe is left around the
                            black. The ground is the colour covering most of the image
                            border, or transparency when the border is transparent; on a
                            white-on-black image the white is the artwork
        --bilevel           Two-tone output by lightness alone (the Potrace-comparable
                            mode, for scans, stamps and signatures). Takes precedence
                            over --monochrome
        --no-gradients      Skip gradient fitting entirely and fill flat. A genuine
                            fast path: gradient fitting dominates runtime
        --no-repair         Skip the self-crossing ring repair pass that runs after
                            fitting
        --strokes           Emit line art as strokes -- one path and one width --
                            instead of as filled outlines. 28% of the corpus is
                            drawn this way and costs 3.3x the artist's parameters
                            as outlines. Declines silently on anything else.
        --no-detect-strokes Write every face as a filled outline. By default, faces
                            of the colour trace that were drawn as strokes (a
                            centreline and one width) are written as stroked paths,
                            wherever that describes their boundary in fewer numbers
                            at no worse a fit (Quality mode; --detect-strokes asks
                            for it explicitly)
        --stroke-balance <f>   Least share of the input's ink the strokes must
                            actually draw, or the drawing falls back to outlines
                            [default: 0.85]
        --stroke-refine <n> Iterations of centreline refinement against the measured
                            coverage, after stroke recovery. 0 skips it  [default: 0]
        --stroke-residual <f>  Residual, per stroke against its own region, above
                            which a stroke falls back to an outline [default: 1.0]
        --lambda-scale <f>  Research: multiply the MDL cost of every parameter. Above
                            1.0 buys a plainer, cheaper description, below 1.0 a more
                            detailed one                              [default: 1.0]
        --bezier-cost <f>   What one Bézier segment costs the MDL objective, in parameters
                            (a line costs 2). Lower draws more curves and fewer straight
                            segments, at some cost in file size. 2 to 12  [default: 6]
        --corner-angle <f>  The turn at a join, in degrees, charged as a full corner.
                            Higher keeps gentler bends smooth. 1 to 60    [default: 10]
        --no-harmonize      Disable repeating shape harmonization (on by default)
        --harmonize         Explicitly enable repeating shape harmonization
        --harmonize-threshold <f> Shape equivalence IoU threshold     [default: 0.92]
        --use-symbols       Emit harmonized shapes as SVG <defs> and <use> instances
        --hypotheses        Also trace with blend absorption off, with a matte instead
                            of native alpha and with merge 0.020, and keep the trace that
                            explains the input in the fewest nats (description length).
                            -6% colour error at 128 px, -1% at 512 px (-9% on the
                            hardest tenth), for about 3.6x the time; off by default
    -q, --quiet             Only write the file
    -V, --version           Print the version
    -h, --help

SUPER-RESOLUTION PRE-PASS:
    For input that has been through something -- JPEG, a screenshot, a resize.
    Upscaling and halving back removes about two thirds of the damage: on JPEG
    q50 it takes colour error from 1.00 to 0.44 and the path count from 20x the
    artist's to 6.8x. On CLEAN input it is three times worse than not using it,
    which is why `auto` measures before deciding.

        --lossy <mode>      auto  read the container: JPEG/lossy WebP -> on (default)
                            on    the source was compressed, whatever the file says
                            off   trust the pixels
        --sr <mode>         off   never (default)
                            on    always clean first
                            auto  trace, measure the fit, clean and retrace only
                                  if the trace disagrees with the input where it
                                  claims to be flat and the input shows resampling
                                  or compression (a lossy file, JPEG ringing, wide
                                  edges); with no upscaler to run (no
                                  tools/inkvec_sr beside the binary) it traces
                                  directly and says so, where `on` fails
        --sr-threshold <f>  Interior residual above which auto cleans [default: 0.5]
                            Clean input reads at most 0.376; JPEG q50 at least 0.650
        --sr-scale <n>      Output scale before tracing              [default: 2]
        --sr-no-recolour    Skip putting flat colours back on the source's values
        --sr-command <cmd>  Upscale with an external command instead of the packaged
                            Python tool. `{in}` and `{out}` are replaced with PNG
                            paths; the command must write an image x4 larger.
                            Quote a program path that contains spaces.

RESTORER PRE-PASS:
    A trained network that removes JPEG, WebP and AI-decoder damage at the input's
    own size. On damaged input it cuts colour error by 28-45% and parameters by
    about 30%; on clean input it costs a few percent of colour accuracy, which is
    why `auto` measures first. Restored input is traced with lossy intake on.

        --restore <mode>    off   never
                            on    always restore first
                            auto  trace, measure the fit, restore and retrace only
                                  if the trace disagrees with the input where it
                                  claims to be flat and the input shows compression
                                  (a lossy file, or JPEG ringing); with no restorer
                                  to run (a
                                  build without the network, no weights) it
                                  traces directly and says so, where `on` fails
                            [default: auto in quality mode when this build
                            can restore, off in fast and balanced]
        --restore-threshold <f>   Interior residual above which auto restores
                            [default: 0.5]
        --restore-weights <file>  The built-in restorer's network: an .onnx export,
                            or Burn .bpk weights; else INKVEC_RESTORE_ONNX /
                            INKVEC_RESTORE_WEIGHTS
        --restore-command <cmd>   Restore with an external command instead. `{in}`
                            and `{out}` are replaced with PNG paths; the command
                            must write a same-size image. Quote a program path
                            that contains spaces.
        --intake-gate <mode>      auto  run SpecPhaseIntakeNet v2 when weights exist
                                        (default in quality mode with restore-model)
                                  on    require SpecPhaseIntakeNet v2
                                  off   disable the neural intake gate
        --intake-gate-weights <file>  Path to intake_gate_v2.onnx; else INKVEC_INTAKE_GATE_ONNX
        --node-placer       Propose artist-style Bézier anchors with node_placer_v2.onnx,
                            strictly guarded by exact two-sided MDL fidelity
        --node-placer-weights <file>  Path to node_placer_v2.onnx; else INKVEC_NODE_PLACER_ONNX

INTAKE SCALE (opt-in; trades structural accuracy for speed):
    Thresholds here are in pixels and were tuned where one pixel was one unit of
    real detail. An upsampled, blurred or photographed image has more pixels than
    detail, and the surplus is not information -- it is what shatters the palette.
    This measures the width of an edge and resamples the input back to one pixel
    per unit of detail. A native render reads exactly 1.00 and is never touched.

    OFF by default, because it is not free. On 8x-upsampled input at 1024 it is
    24x faster with a twelfth of the parameters and half the colour error -- but
    DINO falls 0.954 to 0.916, and DINO is the measure of structure. Turn it on
    when an oversampled input is too slow to trace at all, not to make a good
    trace faster.

        --intake-scale      Resample an oversampled input before tracing
";

/// The process's own command line, parsed by [`parse_args_from`]. `-h` and `-V` print and
/// exit the process from inside the parser; any other problem comes back as an `Err`
/// message for the caller to print above the help text.
pub(crate) fn parse_args() -> Result<Args, String> {
    parse_args_from(std::env::args().skip(1))
}

/// Parse a command line, without the program name, into [`Args`]. Every option starts at
/// its [`Args::default`] value except `quiet`: a library caller wants silence, a person at
/// a terminal wants the log.
///
/// Flags are read left to right and a later one overrides an earlier one (`--harmonize
/// --no-harmonize` ends with harmonization off). The one bare argument is the input; if
/// several are given the last wins, and none at all is the error `no input file`. An
/// unknown flag, a missing value or a value that does not parse is an error naming the
/// flag. Values are only parsed here, not range-checked.
pub(crate) fn parse_args_from(mut it: impl Iterator<Item = String>) -> Result<Args, String> {
    let mut a = Args {
        quiet: false,
        ..Args::default()
    };
    let mut input = None;
    while let Some(flag) = it.next() {
        match flag.as_str() {
            "-h" | "--help" => {
                print!("{}", usage());
                std::process::exit(0);
            }
            "-V" | "--version" => {
                println!("inkvec {}", env!("CARGO_PKG_VERSION"));
                std::process::exit(0);
            }
            "-q" | "--quiet" => a.quiet = true,
            "-o" | "--output" => a.output = Some(it.next().ok_or("--output needs a path")?.into()),
            "--tau" => a.tau = parse_value(&mut it, "--tau")?,
            "--precision" => a.precision = parse_value(&mut it, "--precision")?,
            "--min-area" => a.min_area = parse_value(&mut it, "--min-area")?,
            "--margin" => a.margin = parse_value(&mut it, "--margin")?,
            "--content-units" => a.content_units = true,
            "--max-dim" => a.max_dim = parse_value(&mut it, "--max-dim")?,
            "--time-budget" => a.time_budget = parse_value(&mut it, "--time-budget")?,
            "--strict" => a.strict = true,
            "--uncertainty" => {
                a.uncertainty = Some(it.next().ok_or("--uncertainty needs a path")?.into())
            }
            "--uncertainty-k" => a.uncertainty_k = parse_value(&mut it, "--uncertainty-k")?,
            "--no-background" => a.no_background = true,
            "--no-unblock" => a.no_unblock = true,
            "--no-soft-intake" => a.no_soft_intake = true,
            "--simplify-faint" => a.simplify_faint = true,
            "--layers" => a.layers = true,
            "--cutout" => a.cutout = true,
            "--native-alpha" | "--no-native-alpha" => a.native_alpha = flag == "--native-alpha",
            "--minify" => a.minify = true,
            "--editability" => a.editability = true,
            "--bilevel" => a.bilevel = true,
            "--monochrome" => a.monochrome = true,
            "--lossy" => {
                let v = it.next().ok_or("--lossy needs auto, on or off")?;
                a.lossy = v
                    .parse()
                    .map_err(|_| format!("unknown lossy mode {v:?}; want auto, on or off"))?;
                a.lossy_explicit = true;
            }
            "--intake-gate" => {
                a.intake_gate = Some(
                    it.next()
                        .ok_or("--intake-gate needs auto, on or off")?
                        .parse()?,
                )
            }
            "--intake-gate-weights" => {
                a.intake_gate_weights = Some(
                    it.next()
                        .ok_or("--intake-gate-weights needs a file")?
                        .into(),
                )
            }
            "--node-placer" => a.node_placer = true,
            "--node-placer-weights" => {
                a.node_placer_weights = Some(
                    it.next()
                        .ok_or("--node-placer-weights needs a file")?
                        .into(),
                )
            }
            "--sr" => a.sr = it.next().ok_or("--sr needs auto, on or off")?.parse()?,
            "--sr-threshold" => a.sr_threshold = parse_value(&mut it, "--sr-threshold")?,
            "--sr-scale" => a.sr_scale = parse_value(&mut it, "--sr-scale")?,
            "--sr-no-recolour" => a.sr_no_recolour = true,
            "--intake-scale" => a.intake_scale = true,
            "--strokes" => a.strokes = true,
            "--detect-strokes" | "--no-detect-strokes" => {
                a.detect_strokes = flag == "--detect-strokes"
            }
            "--stroke-residual" => a.stroke_residual = parse_value(&mut it, "--stroke-residual")?,
            "--stroke-refine" => a.stroke_refine = parse_value(&mut it, "--stroke-refine")?,
            "--lambda-scale" => a.lambda_scale = parse_value(&mut it, "--lambda-scale")?,
            "--bezier-cost" => a.bezier_cost = Some(parse_value(&mut it, "--bezier-cost")?),
            "--corner-angle" => a.corner_angle = Some(parse_value(&mut it, "--corner-angle")?),
            "--stroke-balance" => a.stroke_balance = parse_value(&mut it, "--stroke-balance")?,
            "--harmonize" => a.harmonize = true,
            "--no-harmonize" => a.harmonize = false,
            "--harmonize-threshold" => {
                a.harmonize_threshold = parse_value(&mut it, "--harmonize-threshold")?
            }
            "--use-symbols" => a.use_symbols = true,
            "--hypotheses" => a.hypotheses = true,
            "--mode" => a.mode = it.next().ok_or("--mode needs a value")?.parse()?,
            "--sr-command" => {
                a.sr_command = Some(it.next().ok_or("--sr-command needs a command line")?)
            }
            "--restore" => {
                a.restore = Some(
                    it.next()
                        .ok_or("--restore needs auto, on or off")?
                        .parse()?,
                )
            }
            "--restore-threshold" => {
                a.restore_threshold = parse_value(&mut it, "--restore-threshold")?
            }
            "--restore-weights" => {
                a.restore_weights = Some(it.next().ok_or("--restore-weights needs a file")?.into())
            }
            "--restore-command" => {
                a.restore_command = Some(it.next().ok_or("--restore-command needs a command line")?)
            }
            "--no-gradients" => a.no_gradients = true,
            "--no-repair" => a.no_repair = true,
            "--colors" => a.max_colors = parse_value(&mut it, "--colors")?,
            "--merge" => a.merge_distance = parse_value(&mut it, "--merge")?,
            "--merge-colors" => a.merge_colors = color_groups_value(&mut it)?,
            other if other.starts_with('-') => return Err(format!("unknown option {other}")),
            other => input = Some(PathBuf::from(other)),
        }
    }
    a.input = input.ok_or("no input file")?;
    Ok(a)
}

/// `#a,#b;#c>#d,#e=@2`: groups separated by `;`, members within a group by `,`. A member is
/// a colour, or a gradient written as its stop colours joined by `>`. An optional `=` says
/// what the group becomes: `=#rrggbb` a flat colour, `=@n` the n-th member (1-based; a
/// gradient there continues over the rest of the group); without it, the member covering
/// the most of the image. Colours are `#rgb` or `#rrggbb`, `#` optional. Empty groups are
/// skipped, so a trailing `;` is harmless.
///
/// Returns the groups in the order written, colours as sRGB in `[0, 1]`; an empty or
/// all-blank `spec` is no groups. Errors quote what was wrong: a group with no colours
/// before its `=`, an `@n` outside `1..=members`, or a colour that is not hex. Matching the
/// colours to the inks the palette actually found happens later, in
/// `inkvec_trace::regroup`.
pub fn parse_color_groups(spec: &str) -> Result<Vec<inkvec_trace::regroup::InkGroup>, String> {
    use inkvec_trace::regroup::{InkGroup, Member, Target};
    let mut groups = Vec::new();
    for part in spec.split(';') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        let (members, target) = match part.split_once('=') {
            Some((m, t)) => (m, Some(t.trim())),
            None => (part, None),
        };
        let members = members
            .split(',')
            .map(str::trim)
            .filter(|c| !c.is_empty())
            .map(|m| {
                let stops = m
                    .split('>')
                    .map(parse_hex_color)
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(if stops.len() == 1 {
                    Member::Flat(stops[0])
                } else {
                    Member::Gradient(stops)
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        if members.is_empty() {
            return Err(format!("--merge-colors group {part:?} names no colours"));
        }
        let target = match target {
            None => Target::Auto,
            Some(t) => match t.strip_prefix('@') {
                Some(n) => match n.parse::<usize>() {
                    Ok(k) if (1..=members.len()).contains(&k) => Target::Member(k - 1),
                    _ => {
                        return Err(format!(
                            "--merge-colors target {t:?} is not a member of {part:?}"
                        ))
                    }
                },
                None => Target::Colour(parse_hex_color(t)?),
            },
        };
        groups.push(InkGroup { members, target });
    }
    Ok(groups)
}

/// The value of `--merge-colors`, parsed.
fn color_groups_value(
    it: &mut impl Iterator<Item = String>,
) -> Result<Vec<inkvec_trace::regroup::InkGroup>, String> {
    parse_color_groups(&parse_value::<String>(it, "--merge-colors")?)
}

/// `#rgb` or `#rrggbb` (the `#` optional) as sRGB in `[0, 1]`. A short digit stands for
/// itself repeated (`#f80` is `#ff8800`, hence the factor 17), and each byte is divided by
/// 255. Any other length or a non-hex digit is an error quoting the input.
fn parse_hex_color(s: &str) -> Result<[f32; 3], String> {
    let h = s.trim().trim_start_matches('#');
    let digits: Vec<u8> = match h.len() {
        3 => h
            .chars()
            .map(|c| c.to_digit(16).map(|d| (d * 17) as u8))
            .collect::<Option<_>>(),
        6 => (0..3)
            .map(|k| u8::from_str_radix(h.get(2 * k..2 * k + 2)?, 16).ok())
            .collect::<Option<_>>(),
        _ => None,
    }
    .ok_or_else(|| format!("{s:?} is not a colour (want #rgb or #rrggbb)"))?;
    Ok([
        digits[0] as f32 / 255.0,
        digits[1] as f32 / 255.0,
        digits[2] as f32 / 255.0,
    ])
}

/// Take the next argument as the value of `flag` and parse it. On failure the message names
/// both the flag and the value that was rejected.
fn parse_value<T: std::str::FromStr>(
    it: &mut impl Iterator<Item = String>,
    flag: &str,
) -> Result<T, String> {
    let v = it.next().ok_or_else(|| format!("{flag} needs a value"))?;
    v.parse().map_err(|_| format!("bad {flag} value {v:?}"))
}

#[cfg(test)]
mod tests {
    use super::{parse_args_from, Args};
    use std::path::PathBuf;

    fn parse(line: &str) -> Result<Args, String> {
        parse_args_from(line.split_whitespace().map(String::from))
    }

    #[test]
    fn a_bare_input_gets_every_library_default_except_quiet() {
        let parsed = parse("logo.png").expect("parses");
        let expected = Args {
            input: "logo.png".into(),
            quiet: false,
            ..Args::default()
        };
        assert_eq!(format!("{parsed:?}"), format!("{expected:?}"));
    }

    /// `--restore`'s default is the mode's: `auto` in Quality mode when the build can restore,
    /// `off` in Fast and balanced and wherever there is nothing to restore with; a given
    /// value always wins.
    #[test]
    fn the_restorer_defaults_to_auto_in_quality_mode_only() {
        use inkvec_restore::Mode;
        let built_in = cfg!(any(
            feature = "restore-model",
            feature = "restore-burn",
            feature = "restore-wgpu"
        ));
        let quality = parse("logo.png").expect("parses");
        let expect = if built_in { Mode::Auto } else { Mode::Off };
        assert_eq!(quality.restore_mode(), expect);
        let command = parse("logo.png --restore-command my_restore").expect("parses");
        assert_eq!(command.restore_mode(), Mode::Auto);
        for mode in ["fast", "balanced"] {
            let a = parse(&format!(
                "logo.png --mode {mode} --restore-command my_restore"
            ))
            .expect("parses");
            assert_eq!(a.restore_mode(), Mode::Off, "{mode}");
        }
        let fast_auto = parse("logo.png --mode fast --restore auto").expect("parses");
        assert_eq!(fast_auto.restore_mode(), Mode::Auto);
        let quality_off =
            parse("logo.png --restore off --restore-command my_restore").expect("parses");
        assert_eq!(quality_off.restore_mode(), Mode::Off);
    }

    #[test]
    fn flags_set_their_fields() {
        let a = parse("logo.png --tau 3 --cutout -o out.svg --restore on --colors 8 -q")
            .expect("parses");
        assert!(!a.monochrome);
        assert!(parse("logo.png --monochrome").expect("parses").monochrome);
        assert!((a.tau - 3.0).abs() < 1e-12);
        assert!(a.cutout && a.quiet);
        assert!(a.harmonize);
        assert_eq!(a.output, Some(PathBuf::from("out.svg")));
        assert!(matches!(a.restore, Some(inkvec_restore::Mode::On)));
        assert_eq!(a.max_colors, 8);

        assert_eq!(a.mode, super::TraceMode::Quality);
        let fast = parse("logo.png --mode fast").expect("parses");
        assert_eq!(fast.mode, super::TraceMode::Fast);
        let balanced = parse("logo.png --mode Balanced").expect("parses");
        assert_eq!(balanced.mode, super::TraceMode::Balanced);
        assert_eq!(balanced.mode.name(), "balanced");
        assert!(balanced.mode.fast_engine() && fast.mode.fast_engine());
        assert!(!a.mode.fast_engine());
        assert!(parse("logo.png --mode slow")
            .unwrap_err()
            .contains("quality, fast or balanced"));

        let a_opt_out = parse("logo.png --no-harmonize").expect("parses");
        assert!(!a_opt_out.harmonize);

        if inkvec_core::env::raw("INKVEC_NATIVE_ALPHA").is_none() {
            assert!(parse("logo.png").expect("parses").native_alpha);
        }
        assert!(
            !parse("logo.png --no-native-alpha")
                .expect("parses")
                .native_alpha
        );

        // Stroke detection is on unless switched off.
        assert!(parse("logo.png").expect("parses").detect_strokes);
        assert!(
            !parse("logo.png --no-detect-strokes")
                .expect("parses")
                .detect_strokes
        );
        assert!(
            parse("logo.png --no-detect-strokes --detect-strokes")
                .expect("parses")
                .detect_strokes
        );
    }

    #[test]
    fn bad_input_is_an_error_naming_the_problem() {
        assert_eq!(
            parse("logo.png --tau abc").unwrap_err(),
            "bad --tau value \"abc\""
        );
        assert_eq!(parse("logo.png --tau").unwrap_err(), "--tau needs a value");
        assert_eq!(parse("--cutout").unwrap_err(), "no input file");
        assert!(parse("logo.png --bogus")
            .unwrap_err()
            .contains("unknown option --bogus"));
    }

    #[test]
    fn colour_groups_read_members_gradients_and_targets() {
        use super::parse_color_groups;
        use inkvec_trace::regroup::{Member, Target};
        let red = [1.0, 0.0, 0.0];
        let blue = [0.0, 0.0, 1.0];
        let g = parse_color_groups("#f00,ff0000; #f00>#00f, #0000ff =@1 ;;#00f=#FF0000")
            .expect("parses");
        assert_eq!(g.len(), 3);
        assert_eq!(g[0].members, vec![Member::Flat(red), Member::Flat(red)]);
        assert_eq!(g[0].target, Target::Auto);
        assert_eq!(
            g[1].members,
            vec![Member::Gradient(vec![red, blue]), Member::Flat(blue)]
        );
        assert_eq!(g[1].target, Target::Member(0));
        assert_eq!(g[2].target, Target::Colour(red));
        assert!(parse_color_groups("#f00,#00f=@3")
            .unwrap_err()
            .contains("not a member"));
        assert!(parse_color_groups("#f00,#zz0000")
            .unwrap_err()
            .contains("not a colour"));
        assert!(parse_color_groups("=#f00")
            .unwrap_err()
            .contains("names no colours"));
        assert!(parse_color_groups("")
            .expect("empty is no groups")
            .is_empty());
        let a = parse("logo.png --merge-colors #f00,#e00").expect("parses");
        assert_eq!(a.merge_colors.len(), 1);
    }

    #[test]
    fn parse_all_remaining_flags() {
        let cmd = "logo.png \
            --margin 0.1 \
            --content-units \
            --max-dim 128 \
            --time-budget 2.5 \
            --strict \
            --uncertainty unc.svg \
            --uncertainty-k 2.5 \
            --no-background \
            --no-unblock \
            --no-soft-intake \
            --simplify-faint \
            --layers \
            --minify \
            --editability \
            --bilevel \
            --lossy auto \
            --sr auto \
            --sr-threshold 0.05 \
            --sr-scale 2 \
            --sr-no-recolour \
            --sr-command my_sr \
            --intake-scale \
            --strokes \
            --detect-strokes \
            --stroke-residual 0.1 \
            --stroke-refine 3 \
            --lambda-scale 1.2 \
            --bezier-cost 1.5 \
            --corner-angle 60.0 \
            --stroke-balance 0.8 \
            --harmonize \
            --harmonize-threshold 0.04 \
            --use-symbols \
            --hypotheses \
            --restore auto \
            --restore-threshold 0.03 \
            --restore-weights w.onnx \
            --restore-command my_restore \
            --intake-gate on \
            --intake-gate-weights ig.onnx \
            --node-placer \
            --node-placer-weights np.onnx \
            --no-gradients \
            --no-repair \
            --merge 0.02";
        let a = parse(cmd).expect("parses all flags");
        assert_eq!(a.margin, 0.1);
        assert!(a.content_units);
        assert_eq!(a.max_dim, 128);
        assert_eq!(a.time_budget, 2.5);
        assert!(a.strict);
        assert_eq!(a.uncertainty, Some(PathBuf::from("unc.svg")));
        assert_eq!(a.uncertainty_k, 2.5);
        assert!(a.no_background && a.no_unblock && a.no_soft_intake && a.simplify_faint);
        assert!(a.layers && a.minify && a.editability && a.bilevel);
        assert!(matches!(a.lossy, inkvec_sr::Mode::Auto));
        assert!(matches!(a.sr, inkvec_sr::Mode::Auto));
        assert_eq!(a.sr_threshold, 0.05);
        assert_eq!(a.sr_scale, 2);
        assert!(a.sr_no_recolour);
        assert_eq!(a.sr_command.as_deref(), Some("my_sr"));
        assert!(a.intake_scale && a.strokes && a.detect_strokes);
        assert_eq!(a.stroke_residual, 0.1);
        assert_eq!(a.stroke_refine, 3);
        assert_eq!(a.lambda_scale, 1.2);
        assert_eq!(a.bezier_cost, Some(1.5));
        assert_eq!(a.corner_angle, Some(60.0));
        assert_eq!(a.stroke_balance, 0.8);
        assert!(a.harmonize && a.use_symbols && a.hypotheses);
        assert_eq!(a.harmonize_threshold, 0.04);
        assert!(matches!(a.restore, Some(inkvec_restore::Mode::Auto)));
        assert_eq!(a.restore_threshold, 0.03);
        assert_eq!(a.restore_weights, Some(PathBuf::from("w.onnx")));
        assert_eq!(a.restore_command.as_deref(), Some("my_restore"));
        assert!(matches!(a.intake_gate, Some(inkvec_restore::Mode::On)));
        assert_eq!(a.intake_gate_weights, Some(PathBuf::from("ig.onnx")));
        assert!(a.node_placer);
        assert_eq!(a.node_placer_weights, Some(PathBuf::from("np.onnx")));
        assert!(a.no_gradients && a.no_repair);
        assert_eq!(a.merge_distance, 0.02);
    }
}
