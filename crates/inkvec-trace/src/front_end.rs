//! Pieces of the colour front end shared by its entry points: the Quality pipeline
//! ([`crate::trace_color_full_with_alpha`]), the label-map entry
//! ([`crate::trace_color_from_labels`]) and the native-alpha path ([`crate::native`]).
//!
//! Each function here is a stage, or part of one, lifted out of those entry points as it
//! stood, so that the entry points read as the sequence of stages the crate overview lists
//! and no two of them can drift apart on a step they share.

use inkvec_core::progress;

use crate::color::{self, Palette};
use crate::{
    absorb_blend_slivers, coverage, despeckle, diag, gradient, native, reassign_blend_pixels,
    regularize, ColorOptions, Rgba, Stopwatch,
};

/// The pixel noise `σ` the palette starts from, estimated on the luminance of `rgb`.
pub(crate) fn luminance_noise(rgb: &[[f32; 3]], w: usize, h: usize) -> f64 {
    let lum: Vec<f32> = rgb
        .iter()
        .map(|c| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2])
        .collect();
    coverage::estimate_noise(&lum, w, h)
}

/// Report the starting noise estimate to the diagnostic log.
pub(crate) fn report_noise(sigma_noise: f64) {
    if (sigma_noise - coverage::NOISE_FLOOR).abs() < 1e-12 {
        // Pinned at the floor means the estimator measured nothing and the constant is
        // speaking instead. Everything that divides by sigma is then dividing by a
        // constant, which is how a wrong noise gain survived every benchmark in the corpus.
        diag::saturated(
            "noise",
            "sigma_noise",
            sigma_noise,
            coverage::NOISE_FLOOR,
            diag::Stop::Floor,
        );
    } else {
        crate::diag!(
            "noise",
            "sigma_noise={sigma_noise:.5} levels={:.2}",
            sigma_noise * 255.0
        );
    }
}

/// Whether the intake is soft, and the palette settings that follow from it.
pub(crate) struct IntakeGates {
    /// The measured edge width (`coverage::intake_scale`).
    pub(crate) edge_width: f64,
    /// The measured ringing (`coverage::ringing_score`).
    pub(crate) ringing: f64,
    /// The ringing above which the intake counts as soft, for this image's size.
    pub(crate) ringing_gate: f64,
    /// A wide edge, a lossy container or measured ringing.
    pub(crate) soft_intake: bool,
    /// The palette's noise guard, in measured standard deviations.
    pub(crate) noise_sigmas: f32,
    /// The CIEDE2000 distance under which two colours are one ink.
    pub(crate) same_ink_de00: f32,
}

impl IntakeGates {
    /// Measure the intake of `rgb` (`w` x `h`), told whether its container was lossy.
    ///
    /// The noise guard is free on a clean render and costs 2.8 % on the screen set when
    /// it is on, so it is switched by what the raster is: the measured edge width. A
    /// native render has one-pixel edges and the guard stays off, bit-identical to
    /// before; a resampled, blurred or upscaled intake has wider ones, and there the
    /// anti-aliasing ramps carry colours the palette must not take for inks.
    /// ...and by what the file is. Compression damages flat regions without widening an
    /// edge, so `intake_scale` alone leaves the guard off on exactly the input that needs
    /// it most; `lossy_container` supplies the other half.
    /// ...and by what the pixels say, which is the only one of the three a re-encode cannot
    /// launder. `lossy_intake` reads the container, so a JPEG re-saved as PNG defeats it, and
    /// `intake_scale` reads edge width, which compression leaves at 1.00. See
    /// `coverage::ringing_score`.
    pub(crate) fn measure(rgb: &[[f32; 3]], w: usize, h: usize, lossy_intake: bool) -> Self {
        let edge_width = coverage::intake_scale(rgb, w, h);
        let ringing = coverage::ringing_score(rgb, w, h);
        let ringing_gate = if w.min(h) >= color::RINGING_MIN_DIM {
            color::SOFT_RINGING_LARGE
        } else {
            color::SOFT_RINGING
        };
        let soft_intake =
            edge_width > color::SOFT_INTAKE_EDGE || lossy_intake || ringing > ringing_gate;
        let noise_sigmas = if soft_intake {
            color::SOFT_NOISE_SIGMAS
        } else {
            color::NOISE_SIGMAS
        };
        // The ramp between two inks on a soft intake is a family of colours that are not
        // inks; see `color::SOFT_SAME_INK_DE00`.
        let same_ink_de00 = if soft_intake {
            color::SOFT_SAME_INK_DE00
        } else {
            color::SAME_INK_DE00
        };
        Self {
            edge_width,
            ringing,
            ringing_gate,
            soft_intake,
            noise_sigmas,
            same_ink_de00,
        }
    }

    /// Report the native-alpha path's intake measurements to the diagnostic log.
    pub(crate) fn report_native(&self, w: usize, h: usize) {
        let (edge_width, ringing, soft_intake) = (self.edge_width, self.ringing, self.soft_intake);
        crate::diag!(
            "intake",
            "native alpha: w={w} h={h} edge_width={edge_width:.3} ringing={ringing:.4} soft={soft_intake}"
        );
    }

    /// Report the Quality pipeline's intake measurements to the diagnostic log (and, with
    /// `INKVEC_PALDBG`, to stderr).
    pub(crate) fn report(&self, img: &Rgba, opts: &ColorOptions) {
        let Self {
            edge_width,
            ringing,
            ringing_gate,
            soft_intake,
            noise_sigmas,
            same_ink_de00,
        } = *self;
        crate::diag!(
            "intake",
            "w={} h={} edge_width={edge_width:.3} ringing={ringing:.4} lossy={} noise_guard={noise_sigmas} same_ink={same_ink_de00:.2}",
            img.width,
            img.height,
            opts.lossy_intake
        );
        if !soft_intake {
            // The palette's noise guard is switched by this and by nothing else, so a reader
            // asking why an upscaled image kept 13 inks needs to see that the gate was shut.
            diag::saturated(
                "intake",
                "edge_width",
                edge_width,
                color::SOFT_INTAKE_EDGE,
                diag::Stop::GateNeverFired,
            );
        }
        if inkvec_core::env::flag("INKVEC_PALDBG") {
            eprintln!(
                "  intake edge width {edge_width:.2} px, ringing {ringing:.4} (gate {ringing_gate}), lossy {} -> noise guard {noise_sigmas} sigma",
                opts.lossy_intake
            );
        }
    }
}

/// Stages 2 and 3 of the Quality pipeline: the MDL palette, then the nearest ink per
/// pixel; and on a lossy intake what the codec left alone, whose colours the palette takes
/// first ([`color::plateaus`]). Marks `palette` on `sw` and opens `labels`.
pub(crate) fn quality_palette_and_labels(
    img: &Rgba,
    rgb: &[[f32; 3]],
    opts: &ColorOptions,
    sigma_noise: f64,
    gates: &IntakeGates,
    sw: &mut Stopwatch,
) -> (Palette, Vec<u16>, Option<color::plateaus::Plateaus>) {
    let lossy = opts.lossy_intake && !opts.restored;
    let plateaus = lossy.then(|| color::plateaus::Plateaus::of(rgb, img.width, img.height));
    // The image's distinct colours, numbered once for the palette and the labels.
    let ids = color::distinct::ColourIds::of_rgb(rgb);
    let pal = color::extract_palette_mdl_ids(
        rgb,
        &ids,
        img.width,
        img.height,
        opts.merge_distance,
        opts.max_colors,
        color::PaletteEvidence {
            sigma_noise,
            lambda: gradient::bic_lambda(img.width * img.height),
            noise_sigmas: gates.noise_sigmas,
            same_ink_de00: gates.same_ink_de00,
        },
        plateaus.as_ref().map_or(&[], |p| &p.colours),
    );
    sw.mark("palette");
    progress::note(|| format!("{} inks", pal.colors.len()));
    progress::begin("labels");
    let labels = color::label_image_ids(rgb, &ids, &pal);
    drop(ids);
    (pal, labels, plateaus)
}

/// The `INKVEC_LOSSY_REGULARIZE` experiment: re-label a lossy intake with
/// `regularize::labels`. Returns the noise level the trace goes on with.
pub(crate) fn lossy_regularize(
    rgb: &[[f32; 3]],
    labels: &mut [u16],
    img: &Rgba,
    pal: &Palette,
    sigma_noise: f64,
) -> f64 {
    let mut sigma_noise = sigma_noise;
    let sigma_lossy = sigma_noise.max(regularize::residual_sigma(
        rgb, labels, img.width, img.height, pal,
    ));
    let changed = regularize::labels(rgb, labels, img.width, img.height, pal, sigma_lossy);
    if !inkvec_core::env::flag("INKVEC_LOSSY_KEEP_NOISE") {
        sigma_noise = sigma_lossy;
    }
    eprintln!(
        "  lossy regularization: {changed} label updates, noise {:.2}/255",
        sigma_lossy * 255.0
    );
    sigma_noise
}

/// The noise level once there are labels to measure it against (raised, never lowered,
/// and only on a soft intake), then in a `research` build the `INKVEC_INK_IDEA`
/// experiment, which reads both levels. Returns the noise level the trace goes on with.
pub(crate) fn settle_noise(
    rgb: &[[f32; 3]],
    labels: &mut [u16],
    img: &Rgba,
    pal: &Palette,
    gates: &IntakeGates,
    sigma_noise: f64,
) -> f64 {
    let mut sigma_noise = sigma_noise;
    let soft_intake = gates.soft_intake;
    // MEASURE the noise now that there are labels to measure it against, and only when the
    // intake has already given positive evidence of damage.
    //
    // `coverage::estimate_noise` cannot do this. It runs before the palette exists, reads a
    // low quantile over every pixel; vector art is 90% exactly flat, so it returns NOISE_FLOOR
    // for a clean render and a quality-35 JPEG alike (measured: the identical 0.00196 in both
    // cases, while the true deviation rises to 0.0115). Everything downstream that divides by
    // sigma was therefore dividing by a constant on exactly the input that needed it most.
    //
    // `regularize::residual_sigma` has none of those problems: it measures how far each
    // interior pixel sits from its OWN ink, and at a boundary it projects out the direction
    // the anti-aliasing ramp is allowed to move along, so only compression damage is counted.
    // It already existed, and was reachable only behind a CLI flag AND an environment
    // variable, so in practice it never ran. It is one pass over the pixels.
    //
    // Gated on `soft_intake`, which is the same positive evidence that opens the palette
    // guard: a wide edge, a lossy container, or measured ringing. On a clean intake this
    // branch is not taken and the trace is bit-identical to before. It can only ever RAISE
    // the estimate, never lower it, and `residual_sigma` clamps itself to 8 display levels.
    // With the diagnostic on, MEASURE even when the gate is shut, so it can say what the gate
    // is turning down. `coverage::ringing_score` is built around a JPEG artefact and fires on
    // only 21% of VAE output against 88% of JPEG, so the measurement is the more general
    // signal and this is how we find out whether it can gate itself. Without the diagnostic,
    // a shut gate and a clean build read neither number, so neither is computed (on a 2048 px
    // render the two passes cost 50 ms), and the gated branch reuses this measurement.
    let measure = soft_intake || diag::on() || cfg!(feature = "research");
    let measured_always = if measure {
        regularize::residual_sigma(rgb, labels, img.width, img.height, pal)
    } else {
        coverage::NOISE_FLOOR
    };
    if diag::on() {
        let incoherence = regularize::residual_incoherence(rgb, labels, img.width, img.height, pal);
        crate::diag!(
            "noise",
            "residual_sigma={measured_always:.5} levels={:.2} incoherence={incoherence:.3} gate={}",
            measured_always * 255.0,
            soft_intake
        );
    }
    if soft_intake {
        let scale = color::MEASURED_SIGMA_SCALE;
        // `residual_sigma` clamps itself to 8 display levels, which is far too generous for
        // thin-feature content: a diagram is mostly text, and an assumed noise of 8 levels
        // merges a glyph stroke into its background. Measured per class at quality 60, the
        // median escalation is 1.6 levels on diagrams against 3.9 to 4.9 elsewhere, but the
        // diagram TAIL reaches the 8-level ceiling, and those are exactly the files whose
        // colour error doubled. The cap is therefore set from the tail, not the median.
        let cap = color::MEASURED_SIGMA_CAP / 255.0;
        let measured = (measured_always * scale).min(cap);
        if measured > sigma_noise {
            crate::diag!(
                "noise",
                "sigma raised by measurement {:.5} -> {:.5} ({:.2} -> {:.2} levels)",
                sigma_noise,
                measured,
                sigma_noise * 255.0,
                measured * 255.0
            );
            sigma_noise = measured;
        }
    }

    // EXPERIMENT: five ink-grouping rules (`ink_ideas`). Compiled only with the `research`
    // feature, and inert even then unless INKVEC_INK_IDEA is set. Placed after the
    // measured-sigma step so every rule sees the same labels and the same noise level the
    // shipped trace goes on to use.
    #[cfg(feature = "research")]
    if let Some(idea) = inkvec_core::env::text("INKVEC_INK_IDEA") {
        let distinct = |ls: &[u16]| ls.iter().collect::<std::collections::HashSet<_>>().len();
        let inks_before = distinct(labels);
        let t0 = std::time::Instant::now();
        let changed = crate::ink_ideas::apply(
            idea,
            rgb,
            labels,
            pal,
            &crate::ink_ideas::Ctx {
                w: img.width,
                h: img.height,
                sigma: sigma_noise,
                measured_sigma: measured_always,
                edge_width: gates.edge_width,
            },
        );
        crate::diag!(
            "inks",
            "idea={idea} relabelled={changed} inks={inks_before}->{} ms={}",
            distinct(labels),
            t0.elapsed().as_millis()
        );
    }
    sigma_noise
}

/// Close every unlabelled pixel of a caller's label map (`labels[p]` not below
/// `n_labels`, or missing) from its labelled 4-neighbours, one ring at a time.
pub(crate) fn close_unlabelled(labels: &[u16], n_labels: usize, w: usize, h: usize) -> Vec<u16> {
    let n = w * h;
    // Anything the caller did not label is filled in from its labelled 4-neighbours, one
    // ring at a time, so an unlabelled band along a boundary closes from both sides at
    // once rather than being swept in from one.
    let mut labels: Vec<u16> = (0..n)
        .map(|p| match labels.get(p) {
            Some(&l) if (l as usize) < n_labels => l,
            _ => u16::MAX,
        })
        .collect();
    if labels.iter().all(|&l| l == u16::MAX) {
        // Nothing was labelled at all; one face is the only honest answer.
        labels.iter_mut().for_each(|l| *l = 0);
    } else {
        while labels.contains(&u16::MAX) {
            let prev = labels.clone();
            for y in 0..h {
                for x in 0..w {
                    let p = y * w + x;
                    if prev[p] != u16::MAX {
                        continue;
                    }
                    let mut take = |q: usize| {
                        if labels[p] == u16::MAX && prev[q] != u16::MAX {
                            labels[p] = prev[q];
                        }
                    };
                    if x > 0 {
                        take(p - 1);
                    }
                    if x + 1 < w {
                        take(p + 1);
                    }
                    if y > 0 {
                        take(p - w);
                    }
                    if y + 1 < h {
                        take(p + w);
                    }
                }
            }
        }
    }
    labels
}

/// One palette entry per supplied label, standing in for the one `extract_palette_mdl`
/// would have produced: the per-channel median of the label's pixels, weighted by its
/// share of the `n` pixels.
pub(crate) fn palette_of_labels(
    rgb: &[[f32; 3]],
    labels: &[u16],
    n_labels: usize,
    n: usize,
) -> Palette {
    // The stages below read `pal.rgb[l]` as "the ink this region is drawn in": band
    // merging uses it to decide whether a pixel is a blend of two inks, carving uses it to
    // name the region a carved feature was cut from, and boundary unmixing uses it for any
    // label the merge stage left without a fill of its own. The per-channel median is the
    // statistic `fit_flat` uses, and it is the one that survives a label whose region
    // swallowed a feature: a mean would drag the ink colour towards whatever the labelling
    // got wrong.
    let mut px_by_label: Vec<Vec<usize>> = vec![Vec::new(); n_labels.max(1)];
    for (p, &l) in labels.iter().enumerate() {
        if let Some(v) = px_by_label.get_mut(l as usize) {
            v.push(p);
        }
    }
    let denom = n.max(1) as f32;
    let pal_rgb: Vec<[f32; 3]> = px_by_label
        .iter()
        .map(|px| {
            if px.is_empty() {
                return [0.0, 0.0, 0.0];
            }
            let mut c = [0.0f32; 3];
            for (k, ck) in c.iter_mut().enumerate() {
                let mut v: Vec<f32> = px.iter().map(|&p| rgb[p][k]).collect();
                let m = v.len() / 2;
                let (_, med, _) = v.select_nth_unstable_by(m, |a, b| a.total_cmp(b));
                *ck = *med;
            }
            c
        })
        .collect();
    Palette {
        colors: pal_rgb.iter().map(|&c| color::rgb_to_oklab(c)).collect(),
        rgb: pal_rgb,
        weight: px_by_label.iter().map(|v| v.len() as f32 / denom).collect(),
        alpha: vec![1.0; px_by_label.len()],
    }
}

/// The label-map stages that read the same image, palette and noise level: blend
/// absorption, band merging and carving.
pub(crate) struct LabelStages<'a> {
    /// The source, for its size (and its own alpha where none is supplied).
    img: &'a Rgba,
    /// The source composited onto white.
    rgb: &'a [[f32; 3]],
    /// The palette the labels index.
    pal: &'a Palette,
    /// Per-channel pixel noise in sRGB units.
    sigma_noise: f64,
    /// The trace's options.
    opts: &'a ColorOptions,
}

impl<'a> LabelStages<'a> {
    /// The stages over `rgb` (the composite of `img`), the palette `pal` and noise
    /// `sigma_noise`, under `opts`.
    pub(crate) fn new(
        img: &'a Rgba,
        rgb: &'a [[f32; 3]],
        pal: &'a Palette,
        sigma_noise: f64,
        opts: &'a ColorOptions,
    ) -> Self {
        Self {
            img,
            rgb,
            pal,
            sigma_noise,
            opts,
        }
    }

    /// Stage 5, **blend_absorb**: give anti-aliasing slivers and pixels back to the inks
    /// they are blends of, then despeckle again if anything moved.
    pub(crate) fn absorb_blends(
        &self,
        labels: &mut [u16],
        source_alpha: Option<&[f32]>,
        min_region: usize,
    ) {
        let (img, rgb, pal, sigma_noise) = (self.img, self.rgb, self.pal, self.sigma_noise);
        let alpha: Vec<f32> = match source_alpha {
            Some(a) if a.len() == img.width * img.height => a.to_vec(),
            _ => (0..img.width * img.height)
                .map(|p| img.data[p * 4 + 3])
                .collect(),
        };
        let absorbed =
            absorb_blend_slivers(labels, rgb, &alpha, img.width, img.height, pal, sigma_noise);
        let moved =
            reassign_blend_pixels(labels, rgb, &alpha, img.width, img.height, pal, sigma_noise);
        if absorbed > 0 || moved > 0 {
            despeckle(labels, img.width, img.height, min_region);
        }
    }

    /// Stage 6, **merge_bands**: adjacent bands one gradient explains become one label,
    /// and every label gets its fitted fill. Returns `(fills_by_label, label_ink)`, both
    /// empty when `opts.gradients` is off.
    pub(crate) fn merge_bands(&self, labels: &mut [u16]) -> (Vec<gradient::FillFit>, Vec<usize>) {
        let (img, opts) = (self.img, self.opts);
        if opts.gradients {
            gradient::merge_gradient_bands_with_ink(
                labels,
                self.rgb,
                img.width,
                img.height,
                self.pal,
                self.sigma_noise,
                gradient::bic_lambda(img.width * img.height),
                opts.deadline,
            )
        } else {
            (Vec::new(), Vec::new())
        }
    }

    /// [`Self::merge_bands`] with a veto on which palette entries may share a fill
    /// (`gradient::bands::merge_gradient_bands_guarded`).
    pub(crate) fn merge_bands_guarded(
        &self,
        labels: &mut [u16],
        same_class: Option<&(dyn Fn(u16, u16) -> bool + Sync)>,
    ) -> (Vec<gradient::FillFit>, Vec<usize>) {
        let (img, opts) = (self.img, self.opts);
        if opts.gradients {
            gradient::bands::merge_gradient_bands_guarded(
                labels,
                self.rgb,
                img.width,
                img.height,
                self.pal,
                self.sigma_noise,
                gradient::bic_lambda(img.width * img.height),
                opts.deadline,
                same_class,
            )
        } else {
            (Vec::new(), Vec::new())
        }
    }

    /// Stage 7, **carve**: clusters of pixels no fill explains become labels of their own.
    /// Returns how many were carved, or `None` when the stage is off (no gradients, or
    /// `INKVEC_NO_CARVE`).
    pub(crate) fn carve(
        &self,
        labels: &mut [u16],
        fills_by_label: &mut Vec<gradient::FillFit>,
        label_ink: &mut Vec<usize>,
        detail_sigma: Option<f64>,
    ) -> Option<usize> {
        let (img, opts) = (self.img, self.opts);
        if opts.gradients && !inkvec_core::env::flag("INKVEC_NO_CARVE") {
            Some(gradient::carve_residual_features_with_detail_noise(
                labels,
                self.rgb,
                img.width,
                img.height,
                self.pal,
                fills_by_label,
                label_ink,
                self.sigma_noise,
                gradient::bic_lambda(img.width * img.height),
                opts.min_region.max(2),
                detail_sigma,
                crate::codec_band(opts),
            ))
        } else {
            None
        }
    }
}

/// Say on stderr, under `INKVEC_TIMING`, how many features the carve stage cut out.
pub(crate) fn report_carved(carved: Option<usize>) {
    if let Some(carved) = carved {
        if carved > 0 && inkvec_core::env::flag("INKVEC_TIMING") {
            eprintln!("  [t] carved {carved} residual feature(s) into regions");
        }
    }
}

/// The progress log's note after band merging: how many labels got a gradient fill.
pub(crate) fn note_gradient_fills(fills_by_label: &[gradient::FillFit]) {
    progress::note(|| {
        let g = fills_by_label
            .iter()
            .filter(|f| f.model.is_gradient())
            .count();
        format!("{g} gradient fill{}", if g == 1 { "" } else { "s" })
    });
}

/// The residual against the FITTED fill, in display levels: each label's `chi2` summed
/// over its pixels and normalised back by `sigma_noise`.
pub(crate) fn fitted_residual(
    labels: &[u16],
    fills_by_label: &[gradient::FillFit],
    sigma_noise: f64,
) -> f64 {
    let mut counts = vec![0usize; fills_by_label.len()];
    for &l in labels.iter() {
        if let Some(c) = counts.get_mut(l as usize) {
            *c += 1;
        }
    }
    let (mut chi2, mut n) = (0f64, 0usize);
    for (f, &c) in fills_by_label.iter().zip(counts.iter()) {
        if c > 0 && f.chi2.is_finite() {
            chi2 += f.chi2;
            n += c * 3;
        }
    }
    if n > 0 {
        (chi2 / n as f64).sqrt() * sigma_noise * 255.0
    } else {
        0.0
    }
}

/// The faces of a picture: which one every pixel belongs to, and each one's paint.
pub(crate) struct Faces {
    /// The face of every pixel, row by row.
    pub(crate) labels: Vec<u16>,
    /// Each face's fitted fill.
    pub(crate) fill: Vec<gradient::FillFit>,
    /// Each face's ink, by its place in the palette.
    pub(crate) color: Vec<usize>,
    /// Each face's opacity where it meets the ground, when transparency is traced.
    pub(crate) alpha: Option<Vec<f32>>,
    /// Each face's fade, where it has one; empty when transparency is not traced natively.
    pub(crate) fade: Vec<Option<native::Fade>>,
}

impl Faces {
    /// Faces of a picture whose transparency is not traced natively.
    pub(crate) fn opaque(
        labels: Vec<u16>,
        fill: Vec<gradient::FillFit>,
        color: Vec<usize>,
    ) -> Self {
        Self {
            labels,
            fill,
            color,
            alpha: None,
            fade: Vec::new(),
        }
    }
}

/// Each face's fill: the fill of the label it came from (`face_src`), or a flat fill of
/// that label's palette colour when the label has none (`fallback` past the palette).
pub(crate) fn face_fills(
    face_src: &[usize],
    fills_by_label: &[gradient::FillFit],
    pal: &Palette,
    fallback: [f32; 3],
) -> Vec<gradient::FillFit> {
    face_src
        .iter()
        .map(|&l| {
            fills_by_label
                .get(l)
                .cloned()
                .unwrap_or_else(|| gradient::FillFit {
                    model: gradient::FillModel::Flat(pal.rgb.get(l).copied().unwrap_or(fallback)),
                    chi2: 0.0,
                    params: gradient::PARAMS_FLAT,
                    cost: 0.0,
                })
        })
        .collect()
}

/// Each face's palette ink: a label the merger minted (a gradient, or a flat region given
/// its own colour) is not a palette index, so it maps back to the entry it was cut from.
pub(crate) fn face_inks(face_src: &[usize], label_ink: &[usize]) -> Vec<usize> {
    face_src
        .iter()
        .map(|&l| label_ink.get(l).copied().unwrap_or(l))
        .collect()
}
