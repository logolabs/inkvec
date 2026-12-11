//! Trained forensic intake gate (`SpecPhaseIntakeNet v2`, ~3.5M parameters).
//!
//! Classifies whether an input raster is a clean native vector render or carries
//! compression, VAE/AI-decoder, ringing, blur, or dithering artefacts — directly from
//! 16 native-resolution `64x64` RGB patches, with no resizing and no probe trace.
//!
//! Measured on the 246-icon benchmark (`quality-512ss` clean PNG vs. `quality-web`
//! JPEG-reencoded rasters, zero container hint):
//! - Clean 512 px renders: `0.0%` false positives (`clean_prob` mean `0.991`)
//! - Web degraded renders: `100.0%` recall on both `lossy_need` and `restore_need`
//! - Validation suite (5 VAE families, codecs, blur, ringing, dither): `99.41%` clean
//!   accuracy, `98.06%` degraded accuracy, `99.3%` restore recall at `0.5%` FPR.
//!
//! Everything except the ONNX Runtime session ([`OnnxIntakeGate`], behind feature
//! `onnxruntime`) is pure Rust with zero ML runtime dependencies.

use std::error::Error;
use std::path::Path;

use inkvec_trace::Rgba;

use crate::composite_on_white;

/// Number of native-resolution patches extracted per image.
pub const NUM_PATCHES: usize = 16;
/// Patch width and height in pixels (divisible by 2, 4, 8, and 16 for Haar/DCT/mod-16 DFT).
pub const PATCH_SIZE: usize = 64;
/// Number of low-gradient interior patches reserved to expose flat-region VAE/codec/dither noise.
const INTERIOR_PATCHES: usize = 3;
/// Number of sigmoid probability outputs from `intake_gate_v2.onnx`.
pub const NUM_TARGETS: usize = 10;

/// Calibrated `0.5% FPR` threshold for engaging `--lossy on` (noise-aware palette guard).
/// From `intake_gate_v2/runs/full4gpu_5607499/report.json`: `97.74%` recall at `0.5%` FPR.
pub const LOSSY_THRESHOLD: f32 = 0.47031;

/// Calibrated `0.5% FPR` threshold for engaging the trained restorer (`--restore auto`).
/// From `intake_gate_v2/runs/full4gpu_5607499/report.json`: `99.26%` recall at `0.5%` FPR.
pub const RESTORE_THRESHOLD: f32 = 0.14086;

/// Calibrated `0.5% FPR` threshold for engaging super-resolution (`--sr auto`).
/// From `intake_gate_v2/runs/full4gpu_5607499/report.json`: `99.48%` recall at `0.5%` FPR.
pub const SR_THRESHOLD: f32 = 0.05135;

/// Clean-probability cut-off below which an image is considered degraded.
pub const CLEAN_THRESHOLD: f32 = 0.50;

/// The ten calibrated forensic probabilities predicted by `SpecPhaseIntakeNet v2`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IntakeScores {
    /// Overall degradation severity in `[0, 1]`.
    pub severity: f32,
    /// Probability that the noise-aware palette guard (`--lossy on`) helps.
    pub lossy_need: f32,
    /// Probability that the trained denoiser (`--restore on`) helps.
    pub restore_need: f32,
    /// Probability that super-resolution (`--sr on`) helps.
    pub sr_need: f32,
    /// Sinc / Lanczos / unsharp-mask edge ringing strength.
    pub ringing_strength: f32,
    /// JPEG / WebP / AVIF / JP2 codec artefact strength.
    pub codec_strength: f32,
    /// AI image-generator / VAE decoder artefact strength.
    pub vae_strength: f32,
    /// Blur / soft resampling strength.
    pub blur_strength: f32,
    /// Palette quantisation / dithering / grain strength.
    pub dither_strength: f32,
    /// Probability that the input is a genuinely clean native render.
    pub clean_prob: f32,
}

impl IntakeScores {
    /// Construct from the 10-element sigmoid output slice of `intake_gate_v2.onnx`.
    pub fn from_slice(s: &[f32]) -> Result<Self, Box<dyn Error>> {
        if s.len() != NUM_TARGETS {
            return Err(format!(
                "intake gate output has {} values, expected {NUM_TARGETS}",
                s.len()
            )
            .into());
        }
        Ok(Self {
            severity: s[0],
            lossy_need: s[1],
            restore_need: s[2],
            sr_need: s[3],
            ringing_strength: s[4],
            codec_strength: s[5],
            vae_strength: s[6],
            blur_strength: s[7],
            dither_strength: s[8],
            clean_prob: s[9],
        })
    }

    /// Whether the network classifies the image as a clean native render.
    pub fn is_clean(&self) -> bool {
        self.clean_prob >= CLEAN_THRESHOLD
    }

    /// Whether `--lossy on` (noise-aware palette guard) should be enabled.
    ///
    /// Gated by `!is_clean()` so clean native renders never take a false positive.
    pub fn needs_lossy(&self) -> bool {
        !self.is_clean() && self.lossy_need >= LOSSY_THRESHOLD
    }

    /// Whether the trained restorer (`--restore auto`) should run.
    pub fn needs_restore(&self) -> bool {
        !self.is_clean() && self.restore_need >= RESTORE_THRESHOLD
    }

    /// Whether super-resolution (`--sr auto`) is recommended.
    pub fn needs_sr(&self) -> bool {
        !self.is_clean() && self.sr_need >= SR_THRESHOLD
    }

    /// Dominant detected artefact label, for diagnostics.
    pub fn dominant_artefact(&self) -> &'static str {
        let pairs = [
            (self.vae_strength, "vae"),
            (self.codec_strength, "codec"),
            (self.ringing_strength, "ringing"),
            (self.blur_strength, "blur"),
            (self.dither_strength, "dither"),
        ];
        pairs
            .into_iter()
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(_, name)| name)
            .unwrap_or("degraded")
    }

    /// Compact one-line summary for Inkvec's stage log.
    pub fn summary(&self) -> String {
        format!(
            "clean={:.3} lossy={:.3} restore={:.3} sr={:.3} ({}: vae={:.2} codec={:.2} ring={:.2} blur={:.2} dither={:.2})",
            self.clean_prob,
            self.lossy_need,
            self.restore_need,
            self.sr_need,
            self.dominant_artefact(),
            self.vae_strength,
            self.codec_strength,
            self.ringing_strength,
            self.blur_strength,
            self.dither_strength,
        )
    }
}

/// Extract `NUM_PATCHES` (`16`) native-resolution `PATCH_SIZE x PATCH_SIZE` (`64x64`) RGB
/// patches laid out as planar NCHW `f32` in `[0, 1]` (`16 * 3 * 64 * 64` floats).
///
/// Exact port of `intake_gate_v2/patches_v2.py::extract_patches`:
/// - Never resizes the image; edge-pads images smaller than `64` px on either side.
/// - Anchors patch 0 at `(0, 0)` to preserve uncropped codec/VAE block alignment.
/// - Picks top gradient-energy edge patches with spatial spread (`min_dist >= 0.45 * 64`).
/// - Reserves 3 low-gradient interior patches (closest to energy `0.5`) to isolate
///   flat-region VAE/JPEG/dithering noise.
pub fn extract_patches(rgb: &[f32], width: usize, height: usize) -> Vec<f32> {
    let p = PATCH_SIZE;
    let h = height.max(p);
    let w = width.max(p);

    // Quantise to 8-bit sRGB levels and edge-pad to at least 64x64, matching PIL uint8 input.
    let mut img_u8 = vec![0u8; h * w * 3];
    for y in 0..h {
        let sy = y.min(height.saturating_sub(1));
        for x in 0..w {
            let sx = x.min(width.saturating_sub(1));
            let src = (sy * width + sx) * 3;
            let dst = (y * w + x) * 3;
            for c in 0..3 {
                let v = (rgb[src + c].clamp(0.0, 1.0) * 255.0).round() as u8;
                img_u8[dst + c] = v;
            }
        }
    }

    // Rec.709 luminance in [0, 255] and L1 gradient energy map.
    let mut lum = vec![0f32; h * w];
    for i in 0..(h * w) {
        let r = img_u8[i * 3] as f32;
        let g = img_u8[i * 3 + 1] as f32;
        let b = img_u8[i * 3 + 2] as f32;
        lum[i] = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    }

    let mut grad = vec![0f32; h * w];
    for y in 0..h {
        let row = y * w;
        for x in 0..(w - 1) {
            grad[row + x] += (lum[row + x + 1] - lum[row + x]).abs();
        }
    }
    for y in 0..(h - 1) {
        let row = y * w;
        let next = (y + 1) * w;
        for x in 0..w {
            grad[row + x] += (lum[next + x] - lum[row + x]).abs();
        }
    }

    // 2D integral image over gradient energy (f64 to match numpy cumsum).
    let iw = w + 1;
    let mut ii = vec![0f64; (h + 1) * iw];
    for y in 0..h {
        let mut row_sum = 0.0f64;
        for x in 0..w {
            row_sum += grad[y * w + x] as f64;
            ii[(y + 1) * iw + (x + 1)] = ii[y * iw + (x + 1)] + row_sum;
        }
    }

    // Candidate grid matching patches_v2.py: stride = clamp(min(h, w) // 16, 8, 16).
    let max_y = h - p;
    let max_x = w - p;
    let stride = (h.min(w) / 16).clamp(8, 16);
    let mut ys: Vec<usize> = (0..=max_y).step_by(stride).collect();
    if *ys.last().unwrap_or(&0) != max_y {
        ys.push(max_y);
    }
    let mut xs: Vec<usize> = (0..=max_x).step_by(stride).collect();
    if *xs.last().unwrap_or(&0) != max_x {
        xs.push(max_x);
    }

    let inv_area = 1.0 / (p * p) as f64;
    let mut cands: Vec<(usize, usize, f64)> = Vec::with_capacity(ys.len() * xs.len());
    for &cy in &ys {
        let y2 = cy + p;
        for &cx in &xs {
            let x2 = cx + p;
            let sum = ii[y2 * iw + x2] - ii[cy * iw + x2] - ii[y2 * iw + cx] + ii[cy * iw + cx];
            cands.push((cy, cx, sum * inv_area));
        }
    }

    let mut selected: Vec<(usize, usize)> = Vec::with_capacity(NUM_PATCHES);
    let min_dist2 = (p as f64 * 0.45).powi(2);

    // 0. Top-left anchor (0, 0).
    selected.push((0, 0));

    // 1. High-energy edge patches with spatial spread.
    let mut high_order: Vec<usize> = (0..cands.len()).collect();
    high_order.sort_by(|&a, &b| cands[b].2.total_cmp(&cands[a].2));
    let n_edge_target = NUM_PATCHES - INTERIOR_PATCHES;
    for &idx in &high_order {
        if selected.len() >= n_edge_target {
            break;
        }
        let (cy, cx, e) = cands[idx];
        if e < 0.35 && selected.len() > 1 {
            break;
        }
        let far = selected.iter().all(|&(sy, sx)| {
            let dy = cy as f64 - sy as f64;
            let dx = cx as f64 - sx as f64;
            dy * dy + dx * dx >= min_dist2
        });
        if far {
            selected.push((cy, cx));
        }
    }

    // 2. Low-gradient interior patches (closest to energy 0.5).
    let mut low_order: Vec<usize> = (0..cands.len()).collect();
    low_order.sort_by(|&a, &b| {
        (cands[a].2 - 0.5)
            .abs()
            .total_cmp(&(cands[b].2 - 0.5).abs())
    });
    let low_dist2 = min_dist2 * 0.45;
    for &idx in &low_order {
        if selected.len() >= NUM_PATCHES {
            break;
        }
        let (cy, cx, _) = cands[idx];
        let far = selected.iter().all(|&(sy, sx)| {
            let dy = cy as f64 - sy as f64;
            let dx = cx as f64 - sx as f64;
            dy * dy + dx * dx >= low_dist2
        });
        if far {
            selected.push((cy, cx));
        }
    }

    // 3. Top up from highest energy if fewer than NUM_PATCHES were spread-selected.
    for &idx in &high_order {
        if selected.len() >= NUM_PATCHES {
            break;
        }
        selected.push((cands[idx].0, cands[idx].1));
    }
    while selected.len() < NUM_PATCHES {
        selected.push((0, 0));
    }

    // Pack into planar [NUM_PATCHES, 3, PATCH_SIZE, PATCH_SIZE] f32 in [0, 1].
    let plane = p * p;
    let patch_stride = 3 * plane;
    let mut out = vec![0f32; NUM_PATCHES * patch_stride];
    let inv255 = 1.0f32 / 255.0;
    for (k, &(cy, cx)) in selected.iter().take(NUM_PATCHES).enumerate() {
        let base = k * patch_stride;
        for py in 0..p {
            let src_row = (cy + py) * w + cx;
            let dst_row = py * p;
            for px in 0..p {
                let s = (src_row + px) * 3;
                let d = dst_row + px;
                out[base + d] = img_u8[s] as f32 * inv255;
                out[base + plane + d] = img_u8[s + 1] as f32 * inv255;
                out[base + 2 * plane + d] = img_u8[s + 2] as f32 * inv255;
            }
        }
    }
    out
}

/// Extract patches from an [`Rgba`] image after compositing onto white.
pub fn extract_patches_rgba(img: &Rgba) -> Vec<f32> {
    let rgb = composite_on_white(img);
    extract_patches(&rgb, img.width, img.height)
}

/// Trait implemented by any backend that evaluates `SpecPhaseIntakeNet v2`.
pub trait IntakeGate {
    /// Score an RGBA image and return its ten calibrated forensic probabilities.
    fn score(&self, img: &Rgba) -> Result<IntakeScores, Box<dyn Error>>;
    /// One-line backend description for logs.
    fn describe(&self) -> String;
}

/// Locate the default `intake_gate_v2.onnx` export if no explicit path was passed:
/// `INKVEC_INTAKE_GATE_ONNX`, then `intake_gate_v2.onnx` beside the executable, then
/// `crates/inkvec-restore/models/intake_gate_v2.onnx` in a development checkout.
pub fn default_onnx_path() -> Option<std::path::PathBuf> {
    if let Some(p) = std::env::var_os("INKVEC_INTAKE_GATE_ONNX") {
        let pb = std::path::PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let beside = dir.join("intake_gate_v2.onnx");
            if beside.is_file() {
                return Some(beside);
            }
        }
    }
    let dev = Path::new(env!("CARGO_MANIFEST_DIR")).join("models/intake_gate_v2.onnx");
    dev.is_file().then_some(dev)
}

#[cfg(feature = "onnxruntime")]
mod ort_backend {
    use std::error::Error;
    use std::path::Path;
    use std::sync::Mutex;

    use inkvec_trace::Rgba;
    use ort::session::builder::GraphOptimizationLevel;
    use ort::session::Session;
    use ort::value::TensorRef;

    use super::{
        extract_patches_rgba, IntakeGate, IntakeScores, NUM_PATCHES, NUM_TARGETS, PATCH_SIZE,
    };

    const INPUT: &str = "patches";
    const OUTPUT: &str = "scores";

    /// `SpecPhaseIntakeNet v2` executed via ONNX Runtime on the CPU.
    pub struct OnnxIntakeGate {
        session: Mutex<Session>,
    }

    impl std::fmt::Debug for OnnxIntakeGate {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("OnnxIntakeGate").finish_non_exhaustive()
        }
    }

    impl OnnxIntakeGate {
        /// Load `intake_gate_v2.onnx` into an optimised CPU ONNX Runtime session.
        pub fn load(onnx: &Path) -> Result<Self, Box<dyn Error>> {
            if !onnx.is_file() {
                return Err(format!("intake gate ONNX file not found: {}", onnx.display()).into());
            }
            let mut builder = Session::builder()
                .map_err(|e| e.to_string())?
                .with_optimization_level(GraphOptimizationLevel::All)
                .map_err(|e| e.to_string())?;
            let session = builder
                .commit_from_file(onnx)
                .map_err(|e| format!("loading {}: {e}", onnx.display()))?;
            Ok(Self {
                session: Mutex::new(session),
            })
        }

        /// Evaluate the 16 native-resolution patches of `img`.
        pub fn score_rgba(&self, img: &Rgba) -> Result<IntakeScores, Box<dyn Error>> {
            let patches = extract_patches_rgba(img);
            let input = TensorRef::from_array_view((
                [NUM_PATCHES, 3, PATCH_SIZE, PATCH_SIZE],
                patches.as_slice(),
            ))
            .map_err(|e| e.to_string())?;
            let mut session = self
                .session
                .lock()
                .map_err(|_| "intake gate session lock poisoned")?;
            let outputs = session
                .run(ort::inputs![INPUT => input])
                .map_err(|e| format!("intake gate inference: {e}"))?;
            let (_, y) = outputs[OUTPUT]
                .try_extract_tensor::<f32>()
                .map_err(|e| format!("reading intake gate output: {e}"))?;
            if y.len() < NUM_TARGETS {
                return Err(format!(
                    "intake gate output has {} floats, expected {NUM_TARGETS}",
                    y.len()
                )
                .into());
            }
            IntakeScores::from_slice(&y[..NUM_TARGETS])
        }
    }

    impl IntakeGate for OnnxIntakeGate {
        fn score(&self, img: &Rgba) -> Result<IntakeScores, Box<dyn Error>> {
            self.score_rgba(img)
        }

        fn describe(&self) -> String {
            "SpecPhaseIntakeNet v2 (ONNX Runtime, CPU)".into()
        }
    }
}

#[cfg(feature = "onnxruntime")]
pub use ort_backend::OnnxIntakeGate;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_patches_handles_small_and_large_images() {
        // Smaller than 64x64: edge-padded cleanly without panic.
        let small = vec![0.5f32; 20 * 30 * 3];
        let p_small = extract_patches(&small, 30, 20);
        assert_eq!(p_small.len(), NUM_PATCHES * 3 * PATCH_SIZE * PATCH_SIZE);
        assert!(p_small.iter().all(|&v| (v - 128.0 / 255.0).abs() < 1e-5));

        // Realistic 160x160 two-tone square: top-left anchor + high-energy edge patches.
        let (w, h) = (160, 160);
        let mut rgb = vec![1.0f32; w * h * 3];
        for y in 40..120 {
            for x in 40..120 {
                let i = (y * w + x) * 3;
                rgb[i] = 0.0;
                rgb[i + 1] = 0.2;
                rgb[i + 2] = 0.8;
            }
        }
        let patches = extract_patches(&rgb, w, h);
        assert_eq!(patches.len(), NUM_PATCHES * 3 * PATCH_SIZE * PATCH_SIZE);
        assert!(patches.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
    }

    #[test]
    fn calibrated_decision_logic_protects_clean_inputs() {
        let clean = IntakeScores {
            severity: 0.01,
            lossy_need: 0.99,
            restore_need: 0.99,
            sr_need: 0.99,
            ringing_strength: 0.01,
            codec_strength: 0.01,
            vae_strength: 0.01,
            blur_strength: 0.0,
            dither_strength: 0.0,
            clean_prob: 0.95,
        };
        assert!(clean.is_clean());
        assert!(!clean.needs_lossy());
        assert!(!clean.needs_restore());
        assert!(!clean.needs_sr());

        let vae_png = IntakeScores {
            severity: 0.65,
            lossy_need: 0.82,
            restore_need: 0.74,
            sr_need: 0.01,
            ringing_strength: 0.12,
            codec_strength: 0.10,
            vae_strength: 0.88,
            blur_strength: 0.04,
            dither_strength: 0.02,
            clean_prob: 0.02,
        };
        assert!(!vae_png.is_clean());
        assert!(vae_png.needs_lossy());
        assert!(vae_png.needs_restore());
        assert!(!vae_png.needs_sr());
        assert_eq!(vae_png.dominant_artefact(), "vae");
    }
}
