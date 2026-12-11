//! Deciding whether an input is damaged enough to be worth cleaning, and rasterising SVGs.
//!
//! Getting this wrong is expensive in one direction and cheap in the other. A
//! clean image that gets the pre-pass traces three times worse than if it had
//! been left alone (dE00 0.605 against 0.195). A damaged image that misses the
//! pre-pass merely traces the way it does today. So the threshold sits above the
//! worst clean icon rather than between the two means.
//!
//! The signal is the **interior residual**: a traced model is piecewise flat by
//! construction, so wherever it is locally constant the input should be too, and
//! disagreement there is degradation rather than modelling error.
//!
//! Measured over 30 icons in five conditions (`h26_detector_threshold.py`):
//!
//! | condition | min | median | p95 | max |
//! |---|---|---|---|---|
//! | clean | 0.000 | 0.000 | 0.275 | 0.376 |
//! | jpeg-q80 | 0.454 | 0.907 | 1.441 | 2.708 |
//! | jpeg-q50 | 0.650 | 1.241 | 1.942 | 2.669 |
//! | blur-1.0 | 0.274 | 0.914 | 2.332 | 5.524 |
//! | noise-2 | 0.812 | 0.837 | 1.156 | 1.426 |
//!
//! At 0.5 no clean icon is cleaned and 4.2% of damaged ones are missed. Clean
//! and blur-1.0 do overlap, so no threshold separates every condition; JPEG, the
//! case this was built for, is cleanly separated.
//!
//! A cheaper detector was tried and does not work: an 8x8 block signature, which
//! needs no trace at all, reads 2.175 on clean against 2.133 on JPEG q50. `Auto`
//! pays for one extra trace because nothing cheaper discriminates.

use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};

use inkvec_trace::Rgba;

use crate::{clean, vello_render};

/// Interior residual above which an input is treated as degraded.
pub const DEGRADED_RESIDUAL: f64 = 0.5;

/// Which SVG rasterisation engine to use.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SvgEngine {
    /// Vello vector renderer (GPU via `vello`/`wgpu` by default, with automatic CPU fallback
    /// via `vello_cpu`).
    #[default]
    Vello,
    /// Legacy CPU renderer (`resvg` / `tiny-skia`).
    Legacy,
}

impl std::str::FromStr for SvgEngine {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "vello" | "default" => Ok(Self::Vello),
            "legacy" | "resvg" => Ok(Self::Legacy),
            other => Err(format!(
                "unknown SVG engine {other:?}; want vello or legacy (resvg)"
            )),
        }
    }
}

/// Which device Vello should prefer when [`SvgEngine::Vello`] is selected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VelloDevice {
    /// Render on the GPU via `vello` + `wgpu`, automatically falling back to `vello_cpu`
    /// if no compatible GPU is available.
    #[default]
    Gpu,
    /// Force CPU rendering via `vello_cpu`.
    Cpu,
}

impl std::str::FromStr for VelloDevice {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "gpu" | "auto" | "default" => Ok(Self::Gpu),
            "cpu" => Ok(Self::Cpu),
            other => Err(format!("unknown Vello device {other:?}; want gpu or cpu")),
        }
    }
}

// 0 = unset (read env / default), 1 = Vello, 2 = Legacy
static ENGINE_OVERRIDE: AtomicU8 = AtomicU8::new(0);
// 0 = unset (read env / default), 1 = Gpu, 2 = Cpu
static DEVICE_OVERRIDE: AtomicU8 = AtomicU8::new(0);

/// Override the default [`SvgEngine`] for this process, or pass `None` to defer to the
/// `INKVEC_SVG_ENGINE` environment variable (which defaults to [`SvgEngine::Vello`]).
pub fn set_default_engine(engine: Option<SvgEngine>) {
    let val = match engine {
        None => 0,
        Some(SvgEngine::Vello) => 1,
        Some(SvgEngine::Legacy) => 2,
    };
    ENGINE_OVERRIDE.store(val, Ordering::Relaxed);
}

/// Override the default [`VelloDevice`] for this process, or pass `None` to defer to the
/// `INKVEC_VELLO_DEVICE` environment variable (which defaults to [`VelloDevice::Gpu`]).
pub fn set_default_vello_device(device: Option<VelloDevice>) {
    let val = match device {
        None => 0,
        Some(VelloDevice::Gpu) => 1,
        Some(VelloDevice::Cpu) => 2,
    };
    DEVICE_OVERRIDE.store(val, Ordering::Relaxed);
}

/// Return the active [`SvgEngine`], checking any programmatic override first, then
/// `INKVEC_SVG_ENGINE`, and defaulting to [`SvgEngine::Vello`].
pub fn default_engine() -> SvgEngine {
    match ENGINE_OVERRIDE.load(Ordering::Relaxed) {
        1 => SvgEngine::Vello,
        2 => SvgEngine::Legacy,
        _ => inkvec_core::env::text("INKVEC_SVG_ENGINE")
            .and_then(|s| s.parse().ok())
            .unwrap_or(SvgEngine::Vello),
    }
}

/// Return the active [`VelloDevice`], checking any programmatic override first, then
/// `INKVEC_VELLO_DEVICE`, and defaulting to [`VelloDevice::Gpu`].
pub fn default_vello_device() -> VelloDevice {
    match DEVICE_OVERRIDE.load(Ordering::Relaxed) {
        1 => VelloDevice::Gpu,
        2 => VelloDevice::Cpu,
        _ => inkvec_core::env::text("INKVEC_VELLO_DEVICE")
            .and_then(|s| s.parse().ok())
            .unwrap_or(VelloDevice::Gpu),
    }
}

/// Return a human-readable identifier for the active SVG rendering backend:
/// `"vello-gpu"`, `"vello-cpu"`, or `"legacy-resvg"`.
pub fn active_backend_name() -> &'static str {
    match default_engine() {
        SvgEngine::Legacy => "legacy-resvg",
        SvgEngine::Vello => match default_vello_device() {
            VelloDevice::Gpu if vello_render::is_gpu_available() => "vello-gpu",
            _ => "vello-cpu",
        },
    }
}

/// Whether the Vello GPU (`wgpu`) backend is available on this machine.
pub fn is_vello_gpu_available() -> bool {
    vello_render::is_gpu_available()
}

/// What went wrong while rasterising a traced SVG for comparison against the input.
#[derive(Debug)]
pub enum RenderError {
    /// The SVG text could not be parsed. Carries the parser's error message.
    Parse(String),
    /// The render target pixmap could not be allocated.
    Alloc,
}

impl std::fmt::Display for RenderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RenderError::Parse(e) => write!(f, "could not parse the traced SVG: {e}"),
            RenderError::Alloc => write!(f, "could not allocate the render target"),
        }
    }
}

impl std::error::Error for RenderError {}

/// Render an SVG using the legacy `resvg` (`tiny-skia`) backend into premultiplied RGBA8 bytes.
fn render_legacy_premul(
    tree: &resvg::usvg::Tree,
    w: usize,
    h: usize,
    bg: Option<[u8; 4]>,
) -> Result<Vec<u8>, RenderError> {
    let w32 = u32::try_from(w).map_err(|_| RenderError::Alloc)?;
    let h32 = u32::try_from(h).map_err(|_| RenderError::Alloc)?;
    let mut pixmap = resvg::tiny_skia::Pixmap::new(w32, h32).ok_or(RenderError::Alloc)?;
    if let Some([r, g, b, a]) = bg {
        pixmap.fill(resvg::tiny_skia::Color::from_rgba8(r, g, b, a));
    }

    let size = tree.size();
    let transform =
        resvg::tiny_skia::Transform::from_scale(w as f32 / size.width(), h as f32 / size.height());
    resvg::render(tree, transform, &mut pixmap.as_mut());
    Ok(pixmap.take())
}

/// Un-premultiply premultiplied RGBA8 bytes in place into straight RGBA8.
fn unpremultiply_rgba8(data: &mut [u8], bg: Option<[u8; 4]>) {
    if bg.is_none_or(|b| b[3] < 255) {
        for px in data.as_chunks_mut::<4>().0 {
            let a = px[3];
            if a == 0 {
                px[0] = 0;
                px[1] = 0;
                px[2] = 0;
            } else if a < 255 {
                let a_u32 = u32::from(a);
                px[0] = ((u32::from(px[0]) * 255 + a_u32 / 2) / a_u32).min(255) as u8;
                px[1] = ((u32::from(px[1]) * 255 + a_u32 / 2) / a_u32).min(255) as u8;
                px[2] = ((u32::from(px[2]) * 255 + a_u32 / 2) / a_u32).min(255) as u8;
            }
        }
    }
}

/// Render an SVG using the legacy `resvg` (`tiny-skia`) backend into straight RGBA8 bytes.
fn render_legacy_rgba8(
    tree: &resvg::usvg::Tree,
    w: usize,
    h: usize,
    bg: Option<[u8; 4]>,
) -> Result<Vec<u8>, RenderError> {
    let mut data = render_legacy_premul(tree, w, h, bg)?;
    unpremultiply_rgba8(&mut data, bg);
    Ok(data)
}

/// Render an SVG using `resvg` at `ss`x supersampled resolution and box-downsample to `w` x `h`.
fn render_legacy_aa_rgba8(
    tree: &resvg::usvg::Tree,
    w: usize,
    h: usize,
    ss: usize,
    bg: Option<[u8; 4]>,
) -> Result<Vec<u8>, RenderError> {
    if ss == 1 {
        return render_legacy_rgba8(tree, w, h, bg);
    }
    let hi_w = w.checked_mul(ss).ok_or(RenderError::Alloc)?;
    let hi_h = h.checked_mul(ss).ok_or(RenderError::Alloc)?;
    let premul = render_legacy_premul(tree, hi_w, hi_h, bg)?;
    let opaque = bg.is_some_and(|b| b[3] == 255);
    Ok(vello_render::box_downsample_premul_rgba8(
        &premul, w, h, ss, opaque,
    ))
}

/// Parse an SVG first so malformed documents report [`RenderError::Parse`] even when
/// dimensions are invalid (`0` or overflow).
fn parse_tree_checked(
    svg: &str,
    w: usize,
    h: usize,
    ss: usize,
    crisp: bool,
) -> Result<resvg::usvg::Tree, RenderError> {
    let mut opt = resvg::usvg::Options::default();
    if crisp {
        opt.shape_rendering = resvg::usvg::ShapeRendering::CrispEdges;
    }
    let tree =
        resvg::usvg::Tree::from_str(svg, &opt).map_err(|e| RenderError::Parse(e.to_string()))?;
    if w == 0 || h == 0 || ss == 0 {
        return Err(RenderError::Alloc);
    }
    Ok(tree)
}

/// Rasterise an SVG to `w` x `h` straight (unpremultiplied) RGBA8 bytes (`w * h * 4` bytes)
/// using the specified [`SvgEngine`], [`VelloDevice`], anti-aliasing mode (`crisp`), and
/// optional background colour (`bg`).
pub fn render_svg_rgba8(
    svg: &str,
    w: usize,
    h: usize,
    engine: SvgEngine,
    device: VelloDevice,
    crisp: bool,
    bg: Option<[u8; 4]>,
) -> Result<Vec<u8>, RenderError> {
    let tree = parse_tree_checked(svg, w, h, 1, crisp)?;
    match engine {
        SvgEngine::Vello => vello_render::render_usvg_tree_rgba8(&tree, w, h, device, crisp, bg),
        SvgEngine::Legacy => render_legacy_rgba8(&tree, w, h, bg),
    }
}

/// Rasterise an SVG at `ss`x supersampled resolution (`w * ss` x `h * ss`) and
/// box-downsample each `ss` x `ss` block into `w` x `h` straight (unpremultiplied)
/// RGBA8 bytes (`w * h * 4` bytes).
///
/// When [`SvgEngine::Vello`] on [`VelloDevice::Gpu`] is active, the supersampled render
/// and `ss` x `ss` box-filter run directly on the GPU so only the `w` x `h` output is read
/// back. Falls back automatically to CPU (`vello_cpu` or `legacy`).
#[allow(clippy::too_many_arguments)]
pub fn render_svg_aa_rgba8(
    svg: &str,
    w: usize,
    h: usize,
    ss: usize,
    engine: SvgEngine,
    device: VelloDevice,
    crisp: bool,
    bg: Option<[u8; 4]>,
) -> Result<Vec<u8>, RenderError> {
    let tree = parse_tree_checked(svg, w, h, ss, crisp)?;
    match engine {
        SvgEngine::Vello => {
            vello_render::render_usvg_tree_aa_rgba8(&tree, w, h, ss, device, crisp, bg)
        }
        SvgEngine::Legacy => render_legacy_aa_rgba8(&tree, w, h, ss, bg),
    }
}

/// Rasterise an SVG at `ss`x supersampled resolution and box-downsample into `w` x `h`
/// straight [`Rgba`] in `[0, 1]`, using the specified [`SvgEngine`] and [`VelloDevice`].
pub fn render_svg_aa(
    svg: &str,
    w: usize,
    h: usize,
    ss: usize,
    engine: SvgEngine,
    device: VelloDevice,
) -> Result<Rgba, RenderError> {
    let rgba8 = render_svg_aa_rgba8(svg, w, h, ss, engine, device, false, None)?;
    let data = rgba8.into_iter().map(|v| f32::from(v) / 255.0).collect();
    Ok(Rgba {
        width: w,
        height: h,
        data,
    })
}

static NEXT_RESIDUAL_TARGET_ID: AtomicU64 = AtomicU64::new(1);

/// A target image (`[f32; 3]` RGB composited onto white, row-major) prepared for repeated
/// SVG residual evaluation against the same raster (e.g. across `--hypotheses` candidates).
///
/// Holds a unique session identifier so the GPU backend uploads the target buffer at most
/// once across multiple [`render_svg_residual_target`] calls on the same target.
pub struct ResidualTarget<'a> {
    data: &'a [[f32; 3]],
    width: usize,
    height: usize,
    id: u64,
}

impl<'a> ResidualTarget<'a> {
    /// Wrap a `width * height` RGB slice (composited onto white, `0..1`) as a target for
    /// [`render_svg_residual_target`].
    pub fn new(data: &'a [[f32; 3]], width: usize, height: usize) -> Self {
        let id = NEXT_RESIDUAL_TARGET_ID.fetch_add(1, Ordering::Relaxed);
        Self {
            data,
            width,
            height,
            id,
        }
    }
}

/// Compute `Σ_pixels Σ_{R,G,B} (box_avg_on_white(rgba8) - target)²` in `f64` from straight
/// `(w * ss) x (h * ss)` RGBA8 bytes.
fn compute_rss_from_straight_rgba8(
    rgba8: &[u8],
    target: &[[f32; 3]],
    w: usize,
    h: usize,
    ss: usize,
) -> f64 {
    let hi_w = w * ss;
    let area_f = (ss * ss) as f64;
    let mut rss = 0.0f64;
    for y in 0..h {
        for x in 0..w {
            let mut sum_rgb = [0.0f64; 3];
            let mut sum_a = 0.0f64;
            for dy in 0..ss {
                let row = ((y * ss + dy) * hi_w + x * ss) * 4;
                for dx in 0..ss {
                    let p = &rgba8[row + dx * 4..row + dx * 4 + 4];
                    let a = f64::from(p[3]) / 255.0;
                    sum_rgb[0] += (f64::from(p[0]) / 255.0) * a;
                    sum_rgb[1] += (f64::from(p[1]) / 255.0) * a;
                    sum_rgb[2] += (f64::from(p[2]) / 255.0) * a;
                    sum_a += a;
                }
            }
            let t = target[y * w + x];
            let bg_rem = area_f - sum_a;
            for c in 0..3 {
                let avg = (sum_rgb[c] + bg_rem) / area_f;
                let d = avg - f64::from(t[c]);
                rss += d * d;
            }
        }
    }
    rss
}

/// Compute the squared RGB error `Σ_pixels Σ_{R,G,B} (model - target)²` between `svg`
/// (rendered at `ss`x supersampling, composited onto white, and `ss` x `ss` box-averaged)
/// and `target`, using the specified [`SvgEngine`] and [`VelloDevice`].
pub fn render_svg_residual_target(
    svg: &str,
    target: &ResidualTarget<'_>,
    ss: usize,
    engine: SvgEngine,
    device: VelloDevice,
) -> Result<f64, RenderError> {
    let (w, h) = (target.width, target.height);
    let tree = parse_tree_checked(svg, w, h, ss, false)?;
    if target.data.len() != w.checked_mul(h).ok_or(RenderError::Alloc)? {
        return Err(RenderError::Alloc);
    }

    if engine == SvgEngine::Vello
        && device == VelloDevice::Gpu
        && !vello_render::needs_crisp_edges(&tree, false)
    {
        if let Some(rss) =
            vello_render::try_render_gpu_residual(&tree, target.data, target.id, w, h, ss)
        {
            return Ok(rss);
        }
    }

    let hi_w = w.checked_mul(ss).ok_or(RenderError::Alloc)?;
    let hi_h = h.checked_mul(ss).ok_or(RenderError::Alloc)?;
    let rgba8 = match engine {
        SvgEngine::Vello => {
            vello_render::render_usvg_tree_rgba8(&tree, hi_w, hi_h, VelloDevice::Cpu, false, None)?
        }
        SvgEngine::Legacy => render_legacy_rgba8(&tree, hi_w, hi_h, None)?,
    };
    Ok(compute_rss_from_straight_rgba8(
        &rgba8,
        target.data,
        w,
        h,
        ss,
    ))
}

/// Compute the squared RGB error `Σ_pixels Σ_{R,G,B} (model - target)²` between `svg`
/// (rendered at `ss`x supersampling, composited onto white, and `ss` x `ss` box-averaged)
/// and `target`, using the configured default engine and device.
pub fn render_svg_residual(
    svg: &str,
    target: &[[f32; 3]],
    w: usize,
    h: usize,
    ss: usize,
) -> Result<f64, RenderError> {
    let wrapped = ResidualTarget::new(target, w, h);
    render_svg_residual_target(svg, &wrapped, ss, default_engine(), default_vello_device())
}

/// Rasterise an SVG to `w` x `h`, premultiplied alpha undone, in `[0, 1]`, using the
/// specified [`SvgEngine`] and [`VelloDevice`].
pub fn render_svg_with(
    svg: &str,
    w: usize,
    h: usize,
    engine: SvgEngine,
    device: VelloDevice,
) -> Result<Rgba, RenderError> {
    match engine {
        SvgEngine::Legacy => {
            let opt = resvg::usvg::Options::default();
            let tree = resvg::usvg::Tree::from_str(svg, &opt)
                .map_err(|e| RenderError::Parse(e.to_string()))?;
            let mut pixmap =
                resvg::tiny_skia::Pixmap::new(w as u32, h as u32).ok_or(RenderError::Alloc)?;
            let size = tree.size();
            let transform = resvg::tiny_skia::Transform::from_scale(
                w as f32 / size.width(),
                h as f32 / size.height(),
            );
            resvg::render(&tree, transform, &mut pixmap.as_mut());

            let mut data = vec![0.0f32; w * h * 4];
            for (i, px) in pixmap.pixels().iter().enumerate() {
                let a = f32::from(px.alpha()) / 255.0;
                let inv = if a > 0.0 { 1.0 / (a * 255.0) } else { 0.0 };
                data[i * 4] = f32::from(px.red()) * inv;
                data[i * 4 + 1] = f32::from(px.green()) * inv;
                data[i * 4 + 2] = f32::from(px.blue()) * inv;
                data[i * 4 + 3] = a;
            }
            Ok(Rgba {
                width: w,
                height: h,
                data,
            })
        }
        SvgEngine::Vello => {
            let rgba8 = render_svg_rgba8(svg, w, h, SvgEngine::Vello, device, false, None)?;
            let data = rgba8.into_iter().map(|v| f32::from(v) / 255.0).collect();
            Ok(Rgba {
                width: w,
                height: h,
                data,
            })
        }
    }
}

/// Rasterise an SVG to `w` x `h`, premultiplied alpha undone, in [0, 1].
///
/// The SVG's own size is stretched to `w` x `h` independently in each axis, so the caller
/// passes the dimensions of the raster the SVG was traced from. A pixel with zero alpha
/// comes back as transparent black. Fails when the text does not parse or a `0` dimension
/// makes the pixmap impossible.
///
/// Uses [`SvgEngine::Vello`] on [`VelloDevice::Gpu`] (with automatic fallback to
/// [`VelloDevice::Cpu`]) by default, or [`SvgEngine::Legacy`] (`resvg`) when configured via
/// [`set_default_engine`] or `INKVEC_SVG_ENGINE=legacy`.
pub fn render_svg(svg: &str, w: usize, h: usize) -> Result<Rgba, RenderError> {
    render_svg_with(svg, w, h, default_engine(), default_vello_device())
}

/// Disagreement with the input, on an 8-bit scale, where the trace is flat.
///
/// Both images are composited onto white first, so a transparent input and an
/// SVG that draws nothing there agree instead of differing by whatever the PNG
/// happened to store under alpha 0.
///
/// **The normalisation is `sum / 9n`, not the `sum / 3n` an RMS over three
/// channels would give**, so this reads 1/sqrt(3) of the true RMS. That is not a
/// bug to fix: it is the formula every threshold in this module was calibrated
/// against (`h22`, `h26`), and the reference implementation in
/// `tools/inkvec_sr/clean.py` divides by three twice for the same reason.
/// Correcting it without recalibrating [`DEGRADED_RESIDUAL`] would move every
/// clean icon across the threshold -- which is exactly what it did when this was
/// first written the "right" way.
///
/// Written out, with `a_i` and `b_i` the input and model composited on white (sRGB,
/// `0..1`), and `M` the model's flat pixels ([`clean::flat_mask`] with a 1.5-level
/// tolerance on the composited model):
///
/// ```text
/// r = sqrt( Σ_{i ∈ M} Σ_{c ∈ R,G,B} (255 · (b_ic − a_ic))² / (9 · |M|) )
/// ```
///
/// Returns `None` when the trace has too little flat area to judge on (fewer than 100
/// flat pixels) or when the two images differ in size -- the caller should treat that as
/// "cannot tell" rather than as "clean".
pub fn interior_residual(input: &Rgba, model: &Rgba) -> Option<f64> {
    if input.width != model.width || input.height != model.height {
        return None;
    }
    let (a, b) = (clean::on_white(input), clean::on_white(model));

    // Mask the *composited* model, not the raw one. In straight alpha the colour
    // channels are constant across an anti-aliased edge while only alpha moves,
    // so a mask built on them calls every boundary pixel flat -- and boundary
    // pixels are exactly where a trace and its input disagree. Compositing first
    // makes the edge visible to the mask, which is what the reference does.
    let flat_src = Rgba {
        width: model.width,
        height: model.height,
        data: b.iter().flat_map(|p| [p[0], p[1], p[2], 1.0]).collect(),
    };
    let mask = clean::flat_mask(&flat_src, 1.5 / 255.0);
    let n = mask.iter().filter(|&&m| m).count();
    if n < 100 {
        return None;
    }
    let mut acc = 0.0f64;
    for (i, &m) in mask.iter().enumerate() {
        if !m {
            continue;
        }
        for c in 0..3 {
            let d = f64::from(b[i][c] - a[i][c]) * 255.0;
            acc += d * d;
        }
    }
    Some((acc / (n as f64 * 9.0)).sqrt())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solid(w: usize, h: usize, v: f32) -> Rgba {
        Rgba {
            width: w,
            height: h,
            data: (0..w * h).flat_map(|_| [v, v, v, 1.0]).collect(),
        }
    }

    #[test]
    fn identical_images_have_no_residual() {
        let a = solid(32, 32, 0.5);
        assert!(interior_residual(&a, &a).unwrap() < 1e-9);
    }

    #[test]
    fn a_known_offset_matches_the_reference_scale() {
        // A uniform 4-level offset. The true RMS would be 4.0; this metric
        // carries the reference implementation's extra factor of three, so it
        // must read 4/sqrt(3). Pinning the constant here is what stops someone
        // "fixing" the normalisation and silently decalibrating the threshold.
        let a = solid(32, 32, 0.5);
        let b = solid(32, 32, 0.5 + 4.0 / 255.0);
        let r = interior_residual(&a, &b).unwrap();
        let want = 4.0 / 3.0f64.sqrt();
        assert!((r - want).abs() < 0.05, "expected ~{want:.3}, got {r}");
    }

    #[test]
    fn images_of_different_sizes_or_without_flat_area_cannot_be_judged() {
        assert!(interior_residual(&solid(32, 32, 0.5), &solid(32, 16, 0.5)).is_none());
        // 9 x 9 has 49 interior pixels, under the 100 the residual insists on.
        assert!(interior_residual(&solid(9, 9, 0.5), &solid(9, 9, 0.9)).is_none());
        // 12 x 12 has 100, just enough.
        assert!(interior_residual(&solid(12, 12, 0.5), &solid(12, 12, 0.9)).is_some());
    }

    #[test]
    fn transparent_input_agrees_with_an_svg_that_draws_nothing_there() {
        // Colour under alpha 0 is arbitrary; both sides composite to white.
        let clear = Rgba {
            width: 16,
            height: 16,
            data: (0..256).flat_map(|_| [0.3, 0.1, 0.9, 0.0]).collect(),
        };
        let nothing = solid(16, 16, 1.0);
        assert!(interior_residual(&clear, &nothing).unwrap() < 1e-9);
    }

    #[test]
    fn a_broken_svg_is_a_parse_error_and_a_zero_size_is_an_allocation_error() {
        let err = render_svg("<svg", 8, 8).expect_err("unterminated");
        assert!(matches!(err, RenderError::Parse(_)));
        assert!(err.to_string().starts_with("could not parse"));
        let svg = r#"<svg xmlns="http://www.w3.org/2000/svg" width="4" height="4"/>"#;
        let err = render_svg(svg, 0, 8).expect_err("no pixels");
        assert!(matches!(err, RenderError::Alloc));
        assert!(err.to_string().contains("allocate"));
    }

    #[test]
    fn renders_a_trivial_svg() {
        let svg = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10" width="10" height="10"><rect width="10" height="10" fill="#000000"/></svg>"##;
        let img = render_svg(svg, 16, 16).expect("should render");
        assert_eq!((img.width, img.height), (16, 16));
        let p = img.pixel(8, 8);
        assert!(
            p[3] > 0.99 && p[0] < 0.01,
            "expected opaque black, got {p:?}"
        );
    }

    #[test]
    fn vello_gpu_cpu_and_legacy_agree_on_shapes_gradients_and_alpha() {
        let svg = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" width="64" height="64">
            <defs>
                <linearGradient id="g" x1="0" y1="0" x2="64" y2="64" gradientUnits="userSpaceOnUse">
                    <stop offset="0" stop-color="#e63946"/>
                    <stop offset="1" stop-color="#1d3557"/>
                </linearGradient>
            </defs>
            <rect x="4" y="4" width="56" height="56" rx="8" fill="url(#g)"/>
            <circle cx="32" cy="32" r="16" fill="#f1faee" fill-opacity="0.5"/>
            <path d="M16 32 L48 32" stroke="#a8dadc" stroke-width="4" stroke-linecap="round"/>
        </svg>"##;

        let legacy = render_svg_with(svg, 64, 64, SvgEngine::Legacy, VelloDevice::Cpu)
            .expect("legacy render");
        let vello_cpu = render_svg_with(svg, 64, 64, SvgEngine::Vello, VelloDevice::Cpu)
            .expect("vello cpu render");
        let vello_gpu = render_svg_with(svg, 64, 64, SvgEngine::Vello, VelloDevice::Gpu)
            .expect("vello gpu render");

        // Compare mean absolute difference across all channels and pixels.
        let mad_cpu_legacy: f32 = legacy
            .data
            .iter()
            .zip(&vello_cpu.data)
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / (legacy.data.len() as f32);
        let mad_gpu_legacy: f32 = legacy
            .data
            .iter()
            .zip(&vello_gpu.data)
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / (legacy.data.len() as f32);
        let mad_gpu_cpu: f32 = vello_gpu
            .data
            .iter()
            .zip(&vello_cpu.data)
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / (vello_gpu.data.len() as f32);

        assert!(
            mad_cpu_legacy < 0.01,
            "vello_cpu vs legacy MAD too high: {mad_cpu_legacy}"
        );
        assert!(
            mad_gpu_legacy < 0.01,
            "vello_gpu vs legacy MAD too high: {mad_gpu_legacy}"
        );
        assert!(
            mad_gpu_cpu < 0.005,
            "vello_gpu vs vello_cpu MAD too high: {mad_gpu_cpu}"
        );
    }

    #[test]
    fn translucent_unpremultiply_matches_across_engines() {
        let svg = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16" width="16" height="16">
            <rect width="16" height="16" fill="#ff8000" fill-opacity="0.5"/>
        </svg>"##;

        for (engine, dev) in [
            (SvgEngine::Legacy, VelloDevice::Cpu),
            (SvgEngine::Vello, VelloDevice::Cpu),
            (SvgEngine::Vello, VelloDevice::Gpu),
        ] {
            let img = render_svg_with(svg, 16, 16, engine, dev).expect("renders");
            let p = img.pixel(8, 8);
            assert!(
                (p[0] - 1.0).abs() < 0.02
                    && (p[1] - 128.0 / 255.0).abs() < 0.02
                    && p[2] < 0.02
                    && (p[3] - 0.5).abs() < 0.02,
                "engine={engine:?} dev={dev:?} got straight RGBA {p:?}"
            );
        }
    }

    fn aa_test_svg() -> &'static str {
        r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" width="64" height="64">
            <defs>
                <linearGradient id="g" x1="0" y1="0" x2="64" y2="64" gradientUnits="userSpaceOnUse">
                    <stop offset="0" stop-color="#e63946"/>
                    <stop offset="1" stop-color="#1d3557"/>
                </linearGradient>
            </defs>
            <rect x="3" y="3" width="58" height="58" rx="9" fill="url(#g)"/>
            <circle cx="32" cy="32" r="17" fill="#f1faee" fill-opacity="0.55"/>
            <path d="M10 50 Q 32 8, 54 46" fill="none" stroke="#a8dadc" stroke-width="3.5" stroke-linecap="round"/>
        </svg>"##
    }

    fn cpu_box_downsample_straight(
        rgba: &[u8],
        w: usize,
        h: usize,
        ss: usize,
        bg: Option<[u8; 4]>,
    ) -> Vec<u8> {
        let hi_w = w * ss;
        let area = (ss * ss) as f64;
        let opaque = bg.is_some_and(|b| b[3] == 255);
        let mut out = vec![0u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let (mut sr, mut sg, mut sb, mut sa) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
                for dy in 0..ss {
                    let row = ((y * ss + dy) * hi_w + x * ss) * 4;
                    for dx in 0..ss {
                        let p = row + dx * 4;
                        let a = f64::from(rgba[p + 3]) / 255.0;
                        sr += (f64::from(rgba[p]) / 255.0) * a;
                        sg += (f64::from(rgba[p + 1]) / 255.0) * a;
                        sb += (f64::from(rgba[p + 2]) / 255.0) * a;
                        sa += a;
                    }
                }
                let avg_a = sa / area;
                let o = (y * w + x) * 4;
                if opaque {
                    out[o] = ((sr / area).clamp(0.0, 1.0) * 255.0).round() as u8;
                    out[o + 1] = ((sg / area).clamp(0.0, 1.0) * 255.0).round() as u8;
                    out[o + 2] = ((sb / area).clamp(0.0, 1.0) * 255.0).round() as u8;
                    out[o + 3] = 255;
                } else if avg_a > 1e-7 {
                    out[o] = ((sr / sa).clamp(0.0, 1.0) * 255.0).round() as u8;
                    out[o + 1] = ((sg / sa).clamp(0.0, 1.0) * 255.0).round() as u8;
                    out[o + 2] = ((sb / sa).clamp(0.0, 1.0) * 255.0).round() as u8;
                    out[o + 3] = (avg_a.clamp(0.0, 1.0) * 255.0).round() as u8;
                }
            }
        }
        out
    }

    #[test]
    fn gpu_aa_matches_cpu_supersampled_downsample() {
        let svg = aa_test_svg();
        for &(w, h, ss, bg) in &[
            (64, 64, 4, None),
            (64, 64, 8, Some([255, 255, 255, 255])),
            (37, 29, 4, None),
            (37, 29, 3, Some([255, 255, 255, 255])),
        ] {
            let gpu =
                render_svg_aa_rgba8(svg, w, h, ss, SvgEngine::Vello, VelloDevice::Gpu, false, bg)
                    .expect("gpu aa render");
            let hi = render_svg_rgba8(
                svg,
                w * ss,
                h * ss,
                SvgEngine::Vello,
                VelloDevice::Gpu,
                false,
                bg,
            )
            .expect("gpu hi render");
            let cpu_ref = cpu_box_downsample_straight(&hi, w, h, ss, bg);
            let cpu_dev =
                render_svg_aa_rgba8(svg, w, h, ss, SvgEngine::Vello, VelloDevice::Cpu, false, bg)
                    .expect("cpu aa render");
            assert_eq!(gpu.len(), w * h * 4);
            assert_eq!(cpu_ref.len(), w * h * 4);
            let mae_shader: f64 = gpu
                .iter()
                .zip(&cpu_ref)
                .map(|(&a, &b)| (f64::from(a) - f64::from(b)).abs() / 255.0)
                .sum::<f64>()
                / (gpu.len() as f64);
            let mae_cross_dev: f64 = gpu
                .iter()
                .zip(&cpu_dev)
                .map(|(&a, &b)| (f64::from(a) - f64::from(b)).abs() / 255.0)
                .sum::<f64>()
                / (gpu.len() as f64);
            eprintln!(
                "({w}x{h} ss={ss} bg={bg:?}) mae_shader={mae_shader:.6} mae_cross_dev={mae_cross_dev:.6}"
            );
            assert!(
                mae_shader < 1.0 / 255.0,
                "({w}x{h} ss={ss} bg={bg:?}) GPU shader vs CPU box MAE too high: {mae_shader}"
            );
            assert!(
                mae_cross_dev < 0.01,
                "({w}x{h} ss={ss} bg={bg:?}) GPU vs vello-cpu AA MAE too high: {mae_cross_dev}"
            );
        }

        // Also verify `render_svg_aa` (f32 Rgba helper) on flat + curved art.
        let gpu_f32 = render_svg_aa(svg, 48, 48, 4, SvgEngine::Vello, VelloDevice::Gpu).unwrap();
        let cpu_f32 = render_svg_aa(svg, 48, 48, 4, SvgEngine::Vello, VelloDevice::Cpu).unwrap();
        let mae: f32 = gpu_f32
            .data
            .iter()
            .zip(&cpu_f32.data)
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / (gpu_f32.data.len() as f32);
        eprintln!("render_svg_aa (48x48 ss=4) gpu vs vello-cpu f32 MAE={mae:.6}");
        assert!(mae < 0.004, "render_svg_aa f32 MAE too high: {mae}");
    }

    #[test]
    fn gpu_residual_matches_cpu_residual() {
        let svg_a = aa_test_svg();
        let svg_b = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" width="64" height="64">
            <rect x="6" y="6" width="52" height="52" rx="6" fill="#2a9d8f"/>
            <circle cx="30" cy="34" r="15" fill="#e9c46a" fill-opacity="0.7"/>
        </svg>"##;

        for &(w, h, ss) in &[(64, 64, 8), (37, 29, 4)] {
            let rendered_ref =
                render_svg_with(svg_a, w, h, SvgEngine::Vello, VelloDevice::Cpu).unwrap();
            let target_vec = clean::on_white(&rendered_ref);
            let target = ResidualTarget::new(&target_vec, w, h);

            // Evaluate twice with same ResidualTarget to exercise cached GPU target upload.
            let gpu_b1 =
                render_svg_residual_target(svg_b, &target, ss, SvgEngine::Vello, VelloDevice::Gpu)
                    .unwrap();
            let gpu_b2 =
                render_svg_residual_target(svg_b, &target, ss, SvgEngine::Vello, VelloDevice::Gpu)
                    .unwrap();
            assert!((gpu_b1 - gpu_b2).abs() < 1e-12);

            let hi_gpu = render_svg_rgba8(
                svg_b,
                w * ss,
                h * ss,
                SvgEngine::Vello,
                VelloDevice::Gpu,
                false,
                None,
            )
            .unwrap();
            let cpu_on_gpu_hi = compute_rss_from_straight_rgba8(&hi_gpu, &target_vec, w, h, ss);
            let rel_err_shader = (gpu_b1 - cpu_on_gpu_hi).abs() / cpu_on_gpu_hi.max(1e-12);

            let cpu_b =
                render_svg_residual_target(svg_b, &target, ss, SvgEngine::Vello, VelloDevice::Cpu)
                    .unwrap();
            let rel_err_cross = (gpu_b1 - cpu_b).abs() / cpu_b.max(1e-12);
            eprintln!(
                "({w}x{h} ss={ss}) gpu={gpu_b1:.6} cpu_on_gpu_hi={cpu_on_gpu_hi:.6} (rel={rel_err_shader:.2e}) vello_cpu={cpu_b:.6} (rel={rel_err_cross:.2e})"
            );
            assert!(
                rel_err_shader < 1e-4,
                "({w}x{h} ss={ss}) GPU={gpu_b1} vs CPU_on_GPU={cpu_on_gpu_hi} rel_err={rel_err_shader}"
            );
            assert!(
                rel_err_cross < 1e-3,
                "({w}x{h} ss={ss}) GPU={gpu_b1} vs vello-cpu={cpu_b} rel_err={rel_err_cross}"
            );
        }
    }

    #[test]
    fn aa_and_residual_validate_inputs_and_fallback() {
        assert!(matches!(
            render_svg_aa_rgba8(
                "<svg",
                0,
                8,
                4,
                SvgEngine::Vello,
                VelloDevice::Gpu,
                false,
                None
            ),
            Err(RenderError::Parse(_))
        ));
        let valid = r#"<svg xmlns="http://www.w3.org/2000/svg" width="8" height="8"/>"#;
        assert!(matches!(
            render_svg_aa_rgba8(
                valid,
                8,
                8,
                0,
                SvgEngine::Vello,
                VelloDevice::Gpu,
                false,
                None
            ),
            Err(RenderError::Alloc)
        ));
        let target_short = vec![[1.0f32; 3]; 4];
        let wrapped = ResidualTarget::new(&target_short, 4, 4);
        assert!(matches!(
            render_svg_residual_target(valid, &wrapped, 2, SvgEngine::Vello, VelloDevice::Gpu),
            Err(RenderError::Alloc)
        ));
    }
}
