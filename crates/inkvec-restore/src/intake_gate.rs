//! A trained input detector (`SpecPhaseIntakeNet v2`, ~3.5M parameters), for reporting only.
//!
//! Estimates whether an input raster is a clean native vector render or carries
//! compression, VAE/AI-decoder, ringing, blur, or dithering artefacts, directly from
//! 16 native-resolution `64x64` RGB patches, with no resizing and no probe trace.
//!
//! **It decides nothing.** An earlier integration let these scores switch `--lossy` and
//! `--restore` on; the detector itself was right (0 of 738 clean gate inputs flagged, all 246
//! web inputs flagged) but the routing it drove made the gate's `quality-web` row worse. So
//! here the scores are only read out (`inkvec --report-input`), and the trace is the same
//! with or without them.
//!
//! Everything except the ONNX Runtime session ([`OnnxIntakeGate`], behind feature
//! `onnxruntime`) is pure Rust with zero ML runtime dependencies. The model card is
//! `Logolabs/inkvec-intake-gate-001` (`intake_gate_v2.onnx`, SHA-256
//! `f52b2e18...04b5da`).

use std::error::Error;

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

/// Clean-probability cut-off below which an image is reported as degraded (the model card's
/// calibrated `is_clean` threshold).
pub const CLEAN_THRESHOLD: f32 = 0.50;

/// The ten calibrated forensic probabilities predicted by `SpecPhaseIntakeNet v2`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IntakeScores {
    /// Overall degradation severity in `[0, 1]`.
    pub severity: f32,
    /// The model's estimate that the noise-aware palette guard (`--lossy on`) would help.
    /// Reported only; nothing acts on it.
    pub lossy_need: f32,
    /// The model's estimate that the trained restorer (`--restore on`) would help.
    /// Reported only; nothing acts on it.
    pub restore_need: f32,
    /// The model's estimate that super-resolution (`--sr on`) would help.
    /// Reported only; nothing acts on it.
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

    /// The strongest artefact score, with its name: `vae`, `codec`, `ringing`, `blur` or
    /// `dither`. Only meaningful when [`IntakeScores::is_clean`] is false.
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
    let img_u8 = quantise_padded(rgb, width, height, w, h);
    let ii = gradient_integral(&img_u8, w, h);
    let cands = candidates(&ii, w, h);
    let selected = select_patches(&cands);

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

/// Quantise to 8-bit sRGB levels and edge-pad to at least 64x64 (`w x h`), matching PIL
/// uint8 input.
fn quantise_padded(rgb: &[f32], width: usize, height: usize, w: usize, h: usize) -> Vec<u8> {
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
    img_u8
}

/// Rec.709 luminance in [0, 255], its L1 gradient energy, and the 2D integral image over
/// that energy (f64 to match numpy cumsum), `(h + 1) x (w + 1)`.
fn gradient_integral(img_u8: &[u8], w: usize, h: usize) -> Vec<f64> {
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
    ii
}

/// Candidate patch corners and their mean gradient energy, on the grid of `patches_v2.py`:
/// stride = clamp(min(h, w) // 16, 8, 16), last row and column included.
fn candidates(ii: &[f64], w: usize, h: usize) -> Vec<(usize, usize, f64)> {
    let p = PATCH_SIZE;
    let iw = w + 1;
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
    cands
}

/// The anchor, the spread high-energy edge patches, the interior patches, then top-up:
/// `NUM_PATCHES` corners in that order.
fn select_patches(cands: &[(usize, usize, f64)]) -> Vec<(usize, usize)> {
    let p = PATCH_SIZE;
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
    selected
}

/// Extract patches from an [`Rgba`] image after compositing onto white.
pub fn extract_patches_rgba(img: &Rgba) -> Vec<f32> {
    let rgb = composite_on_white(img);
    extract_patches(&rgb, img.width, img.height)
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

    use super::{extract_patches_rgba, IntakeScores, NUM_PATCHES, NUM_TARGETS, PATCH_SIZE};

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
}

#[cfg(feature = "onnxruntime")]
pub use ort_backend::OnnxIntakeGate;

#[cfg(test)]
mod tests {
    use super::*;

    const PATCH_FLOATS: usize = 3 * PATCH_SIZE * PATCH_SIZE;

    /// The patch at index `k`, as `(r, g, b)` at `(x, y)` inside it.
    fn texel(patches: &[f32], k: usize, x: usize, y: usize) -> (f32, f32, f32) {
        let plane = PATCH_SIZE * PATCH_SIZE;
        let base = k * PATCH_FLOATS + y * PATCH_SIZE + x;
        (
            patches[base],
            patches[base + plane],
            patches[base + 2 * plane],
        )
    }

    /// A 160x160 white image with a blue square from 40 to 120 on both axes.
    fn square() -> (Vec<f32>, usize, usize) {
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
        (rgb, w, h)
    }

    #[test]
    fn a_small_image_is_edge_padded_not_resized() {
        let small = vec![0.5f32; 20 * 30 * 3];
        let p = extract_patches(&small, 30, 20);
        assert_eq!(p.len(), NUM_PATCHES * PATCH_FLOATS);
        // 0.5 quantises to level 128 (round half away from zero), as PIL's uint8 does.
        assert!(p.iter().all(|&v| (v - 128.0 / 255.0).abs() < 1e-6));
    }

    #[test]
    fn values_are_8_bit_levels_in_planar_rgb_order() {
        let (rgb, w, h) = square();
        let p = extract_patches(&rgb, w, h);
        assert_eq!(p.len(), NUM_PATCHES * PATCH_FLOATS);
        for &v in &p {
            let level = v * 255.0;
            assert!(
                (level - level.round()).abs() < 1e-3,
                "{v} is not an 8-bit level"
            );
        }
        // Patch 0 is anchored at (0, 0): its pixel (50, 50) is inside the square, and the
        // planes come R, G, B.
        let (r, g, b) = texel(&p, 0, 50, 50);
        assert_eq!(r, 0.0);
        assert!((g - 51.0 / 255.0).abs() < 1e-6);
        assert!((b - 204.0 / 255.0).abs() < 1e-6);
        assert_eq!(texel(&p, 0, 10, 10), (1.0, 1.0, 1.0));
    }

    #[test]
    fn edge_patches_straddle_the_square_and_selection_is_deterministic() {
        let (rgb, w, h) = square();
        let p = extract_patches(&rgb, w, h);
        // Patch 1 is the highest-energy candidate, so it holds both colours.
        let mut white = false;
        let mut blue = false;
        for y in 0..PATCH_SIZE {
            for x in 0..PATCH_SIZE {
                match texel(&p, 1, x, y) {
                    (1.0, 1.0, 1.0) => white = true,
                    (0.0, _, _) => blue = true,
                    _ => {}
                }
            }
        }
        assert!(white && blue, "patch 1 should sit on the square's edge");
        assert_eq!(p, extract_patches(&rgb, w, h));
    }

    #[test]
    fn transparent_pixels_are_composited_on_white() {
        let img = Rgba {
            width: 64,
            height: 64,
            data: [0.0f32, 0.0, 0.0, 0.0].repeat(64 * 64),
        };
        let p = extract_patches_rgba(&img);
        assert!(p.iter().all(|&v| v == 1.0));
    }

    #[test]
    fn scores_map_by_position_and_clean_uses_the_calibrated_threshold() {
        let raw = [0.65, 0.82, 0.74, 0.01, 0.12, 0.10, 0.88, 0.04, 0.02, 0.02];
        let s = IntakeScores::from_slice(&raw).expect("ten values");
        assert_eq!(s.severity, 0.65);
        assert_eq!(s.codec_strength, 0.10);
        assert_eq!(s.vae_strength, 0.88);
        assert_eq!(s.clean_prob, 0.02);
        assert!(!s.is_clean());
        assert_eq!(s.dominant_artefact(), "vae");
        assert!(IntakeScores::from_slice(&raw[..9]).is_err());

        let mut edge = raw;
        edge[9] = CLEAN_THRESHOLD;
        assert!(IntakeScores::from_slice(&edge).unwrap().is_clean());
    }
}
