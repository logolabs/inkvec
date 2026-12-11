//! Vello-based SVG rasterisation (GPU via `vello` + `wgpu` by default, with automatic
//! fallback to CPU via `vello_cpu`).

use kurbo::{Affine, BezPath, Cap, Join, PathEl, Point, Rect, Shape, Stroke};
use peniko::color::DynamicColor;
use peniko::{BlendMode, Brush, Color, ColorStop, Extend, Fill, Gradient, Mix};
use resvg::usvg;

use crate::detect::{RenderError, VelloDevice};

/// Convert a [`usvg::Transform`] into a [`kurbo::Affine`].
fn to_affine(ts: &usvg::Transform) -> Affine {
    Affine::new([
        f64::from(ts.sx),
        f64::from(ts.ky),
        f64::from(ts.kx),
        f64::from(ts.sy),
        f64::from(ts.tx),
        f64::from(ts.ty),
    ])
}

/// Convert a [`usvg::Stroke`] into a [`kurbo::Stroke`].
fn to_stroke(stroke: &usvg::Stroke) -> Stroke {
    let mut conv = Stroke::new(f64::from(stroke.width().get()))
        .with_caps(match stroke.linecap() {
            usvg::LineCap::Butt => Cap::Butt,
            usvg::LineCap::Round => Cap::Round,
            usvg::LineCap::Square => Cap::Square,
        })
        .with_join(match stroke.linejoin() {
            usvg::LineJoin::Miter | usvg::LineJoin::MiterClip => Join::Miter,
            usvg::LineJoin::Round => Join::Round,
            usvg::LineJoin::Bevel => Join::Bevel,
        })
        .with_miter_limit(f64::from(stroke.miterlimit().get()));
    if let Some(dash_array) = stroke.dasharray().as_ref() {
        conv = conv.with_dashes(
            f64::from(stroke.dashoffset()),
            dash_array.iter().map(|&x| f64::from(x)),
        );
    }
    conv
}

/// Append a [`usvg::tiny_skia_path::Path`] (with an optional local transform) onto `out`.
fn append_tiny_path(path: &usvg::tiny_skia_path::Path, xform: Affine, out: &mut BezPath) {
    let mut just_closed = false;
    let mut most_recent_initial = Point::ZERO;
    for elt in path.segments() {
        match elt {
            usvg::tiny_skia_path::PathSegment::MoveTo(p) => {
                if std::mem::take(&mut just_closed) {
                    out.move_to(most_recent_initial);
                }
                most_recent_initial = xform * Point::new(f64::from(p.x), f64::from(p.y));
                out.move_to(most_recent_initial);
            }
            usvg::tiny_skia_path::PathSegment::LineTo(p) => {
                if std::mem::take(&mut just_closed) {
                    out.move_to(most_recent_initial);
                }
                out.line_to(xform * Point::new(f64::from(p.x), f64::from(p.y)));
            }
            usvg::tiny_skia_path::PathSegment::QuadTo(p1, p2) => {
                if std::mem::take(&mut just_closed) {
                    out.move_to(most_recent_initial);
                }
                out.quad_to(
                    xform * Point::new(f64::from(p1.x), f64::from(p1.y)),
                    xform * Point::new(f64::from(p2.x), f64::from(p2.y)),
                );
            }
            usvg::tiny_skia_path::PathSegment::CubicTo(p1, p2, p3) => {
                if std::mem::take(&mut just_closed) {
                    out.move_to(most_recent_initial);
                }
                out.curve_to(
                    xform * Point::new(f64::from(p1.x), f64::from(p1.y)),
                    xform * Point::new(f64::from(p2.x), f64::from(p2.y)),
                    xform * Point::new(f64::from(p3.x), f64::from(p3.y)),
                );
            }
            usvg::tiny_skia_path::PathSegment::Close => {
                just_closed = true;
                out.close_path();
            }
        }
    }
}

/// Approximate the largest axis scale of `xform` so curve flattening meets a device-pixel tolerance.
fn affine_max_scale(xform: Affine) -> f64 {
    let [a, b, c, d, _, _] = xform.as_coeffs();
    a.hypot(b).max(c.hypot(d)).max(1e-3)
}

/// Flatten quadratic/cubic curves on CPU to `device_tol` device pixels when present.
///
/// Both `vello` GPU (`flatten.wgsl`) and `vello_cpu` default to a 0.25 px flattening
/// tolerance on curves, which visibly erodes small curved rims and sub-pixel seam overlaps.
fn flatten_curves_if_needed(path: &BezPath, xform: Affine, device_tol: f64) -> Option<BezPath> {
    if !path
        .elements()
        .iter()
        .any(|el| matches!(el, PathEl::QuadTo(..) | PathEl::CurveTo(..)))
    {
        return None;
    }
    let local_tol = (device_tol / affine_max_scale(xform)).max(1e-5);
    let mut flat = BezPath::new();
    kurbo::flatten(path.iter(), local_tol, |el| flat.push(el));
    Some(flat)
}

/// Convert a [`usvg::Path`] into a [`kurbo::BezPath`].
fn to_bez_path(path: &usvg::Path) -> BezPath {
    let mut out = BezPath::new();
    append_tiny_path(path.data(), Affine::IDENTITY, &mut out);
    out
}

/// Convert a [`usvg::SpreadMethod`] into a [`peniko::Extend`].
fn to_extend(method: usvg::SpreadMethod) -> Extend {
    match method {
        usvg::SpreadMethod::Pad => Extend::Pad,
        usvg::SpreadMethod::Reflect => Extend::Reflect,
        usvg::SpreadMethod::Repeat => Extend::Repeat,
    }
}

/// Convert a [`usvg::Paint`] and [`usvg::Opacity`] into a [`peniko::Brush`] and brush transform.
fn to_brush(paint: &usvg::Paint, opacity: usvg::Opacity) -> Option<(Brush, Affine)> {
    match paint {
        usvg::Paint::Color(c) => Some((
            Brush::Solid(Color::from_rgba8(c.red, c.green, c.blue, opacity.to_u8())),
            Affine::IDENTITY,
        )),
        usvg::Paint::LinearGradient(gr) => {
            let stops: Vec<ColorStop> = gr
                .stops()
                .iter()
                .map(|stop| ColorStop {
                    offset: stop.offset().get(),
                    color: DynamicColor::from_alpha_color(Color::from_rgba8(
                        stop.color().red,
                        stop.color().green,
                        stop.color().blue,
                        (stop.opacity() * opacity).to_u8(),
                    )),
                })
                .collect();
            let start = Point::new(f64::from(gr.x1()), f64::from(gr.y1()));
            let end = Point::new(f64::from(gr.x2()), f64::from(gr.y2()));
            let transform = to_affine(&gr.transform());
            let gradient = Gradient::new_linear(start, end)
                .with_extend(to_extend(gr.spread_method()))
                .with_stops(stops.as_slice());
            Some((Brush::Gradient(gradient), transform))
        }
        usvg::Paint::RadialGradient(gr) => {
            let stops: Vec<ColorStop> = gr
                .stops()
                .iter()
                .map(|stop| ColorStop {
                    offset: stop.offset().get(),
                    color: DynamicColor::from_alpha_color(Color::from_rgba8(
                        stop.color().red,
                        stop.color().green,
                        stop.color().blue,
                        (stop.opacity() * opacity).to_u8(),
                    )),
                })
                .collect();
            let start_center = Point::new(f64::from(gr.fx()), f64::from(gr.fy()));
            let start_radius = gr.fr().get();
            let end_center = Point::new(f64::from(gr.cx()), f64::from(gr.cy()));
            let end_radius = gr.r().get();
            let transform = to_affine(&gr.transform());
            let gradient =
                Gradient::new_two_point_radial(start_center, start_radius, end_center, end_radius)
                    .with_extend(to_extend(gr.spread_method()))
                    .with_stops(stops.as_slice());
            Some((Brush::Gradient(gradient), transform))
        }
        usvg::Paint::Pattern(_) => None,
    }
}

/// Convert [`usvg::BlendMode`] into [`peniko::BlendMode`].
fn to_blend_mode(mode: usvg::BlendMode) -> BlendMode {
    match mode {
        usvg::BlendMode::Normal => Mix::Normal.into(),
        usvg::BlendMode::Multiply => Mix::Multiply.into(),
        usvg::BlendMode::Screen => Mix::Screen.into(),
        usvg::BlendMode::Overlay => Mix::Overlay.into(),
        usvg::BlendMode::Darken => Mix::Darken.into(),
        usvg::BlendMode::Lighten => Mix::Lighten.into(),
        usvg::BlendMode::ColorDodge => Mix::ColorDodge.into(),
        usvg::BlendMode::ColorBurn => Mix::ColorBurn.into(),
        usvg::BlendMode::HardLight => Mix::HardLight.into(),
        usvg::BlendMode::SoftLight => Mix::SoftLight.into(),
        usvg::BlendMode::Difference => Mix::Difference.into(),
        usvg::BlendMode::Exclusion => Mix::Exclusion.into(),
        usvg::BlendMode::Hue => Mix::Hue.into(),
        usvg::BlendMode::Saturation => Mix::Saturation.into(),
        usvg::BlendMode::Color => Mix::Color.into(),
        usvg::BlendMode::Luminosity => Mix::Luminosity.into(),
    }
}

/// Collect clip paths from a [`usvg::ClipPath`] into `out`.
fn collect_clip_paths(group: &usvg::Group, transform: Affine, out: &mut BezPath, rule: &mut Fill) {
    for child in group.children() {
        match child {
            usvg::Node::Path(p) if p.is_visible() => {
                if let Some(fill) = p.fill() {
                    if fill.rule() == usvg::FillRule::EvenOdd {
                        *rule = Fill::EvenOdd;
                    }
                }
                append_tiny_path(p.data(), transform, out);
            }
            usvg::Node::Group(g) => {
                collect_clip_paths(g, transform * to_affine(&g.transform()), out, rule);
            }
            usvg::Node::Text(t) => {
                let g = t.flattened();
                collect_clip_paths(g, transform * to_affine(&g.transform()), out, rule);
            }
            _ => {}
        }
    }
}

/// Common sink interface implemented by both `vello::Scene` (GPU) and `vello_cpu::RenderContext` (CPU).
trait VelloSink {
    fn set_antialiasing(&mut self, aa: bool);
    fn push_layer(
        &mut self,
        clip_rule: Fill,
        blend: BlendMode,
        alpha: f32,
        transform: Affine,
        clip: &BezPath,
    );
    fn pop_layer(&mut self);
    fn fill(
        &mut self,
        fill: Fill,
        transform: Affine,
        brush: &Brush,
        brush_transform: Affine,
        path: &BezPath,
    );
    fn stroke(
        &mut self,
        stroke: &Stroke,
        transform: Affine,
        brush: &Brush,
        brush_transform: Affine,
        path: &BezPath,
    );
}

impl VelloSink for vello_cpu::RenderContext {
    fn set_antialiasing(&mut self, aa: bool) {
        self.set_aliasing_threshold(if aa { None } else { Some(128) });
    }

    fn push_layer(
        &mut self,
        clip_rule: Fill,
        blend: BlendMode,
        alpha: f32,
        transform: Affine,
        clip: &BezPath,
    ) {
        self.set_transform(transform);
        self.set_fill_rule(clip_rule);
        self.push_layer(Some(clip), Some(blend), Some(alpha), None, None);
    }

    fn pop_layer(&mut self) {
        self.pop_layer();
    }

    fn fill(
        &mut self,
        fill: Fill,
        transform: Affine,
        brush: &Brush,
        brush_transform: Affine,
        path: &BezPath,
    ) {
        self.set_transform(transform);
        self.set_fill_rule(fill);
        self.set_paint_transform(brush_transform);
        match brush {
            Brush::Solid(c) => self.set_paint(*c),
            Brush::Gradient(g) => self.set_paint(g.clone()),
            Brush::Image(_) => return,
        }
        self.fill_path(path);
    }

    fn stroke(
        &mut self,
        stroke: &Stroke,
        transform: Affine,
        brush: &Brush,
        brush_transform: Affine,
        path: &BezPath,
    ) {
        self.set_transform(transform);
        self.set_stroke(stroke.clone());
        self.set_paint_transform(brush_transform);
        match brush {
            Brush::Solid(c) => self.set_paint(*c),
            Brush::Gradient(g) => self.set_paint(g.clone()),
            Brush::Image(_) => return,
        }
        self.stroke_path(path);
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl VelloSink for vello::Scene {
    fn set_antialiasing(&mut self, _aa: bool) {}

    fn push_layer(
        &mut self,
        clip_rule: Fill,
        blend: BlendMode,
        alpha: f32,
        transform: Affine,
        clip: &BezPath,
    ) {
        self.push_layer(clip_rule, blend, alpha, transform, clip);
    }

    fn pop_layer(&mut self) {
        self.pop_layer();
    }

    fn fill(
        &mut self,
        fill: Fill,
        transform: Affine,
        brush: &Brush,
        brush_transform: Affine,
        path: &BezPath,
    ) {
        self.fill(fill, transform, brush, Some(brush_transform), path);
    }

    fn stroke(
        &mut self,
        stroke: &Stroke,
        transform: Affine,
        brush: &Brush,
        brush_transform: Affine,
        path: &BezPath,
    ) {
        self.stroke(stroke, transform, brush, Some(brush_transform), path);
    }
}

/// Render a [`usvg::Group`] into a [`VelloSink`].
fn render_group_to_sink<S: VelloSink>(
    sink: &mut S,
    group: &usvg::Group,
    parent_transform: Affine,
    is_root: bool,
    force_crisp: bool,
) {
    let transform = parent_transform * to_affine(&group.transform());
    let needs_layer = !is_root
        && (group.should_isolate()
            || group.clip_path().is_some()
            || group.opacity().get() < 1.0
            || group.blend_mode() != usvg::BlendMode::Normal);

    if needs_layer {
        let blend = to_blend_mode(group.blend_mode());
        let alpha = group.opacity().get();
        let mut clip_rule = Fill::NonZero;
        let mut clip_bez = BezPath::new();
        if let Some(clip) = group.clip_path() {
            collect_clip_paths(
                clip.root(),
                to_affine(&clip.transform()),
                &mut clip_bez,
                &mut clip_rule,
            );
        }
        if clip_bez.elements().is_empty() {
            let bb = group.layer_bounding_box();
            let rect = Rect::from_origin_size(
                (f64::from(bb.x()), f64::from(bb.y())),
                (f64::from(bb.width()), f64::from(bb.height())),
            );
            clip_bez = rect.to_path(0.1);
        }
        sink.push_layer(clip_rule, blend, alpha, transform, &clip_bez);
    }

    for node in group.children() {
        match node {
            usvg::Node::Group(g) => {
                render_group_to_sink(sink, g, transform, false, force_crisp);
            }
            usvg::Node::Path(path) => {
                if !path.is_visible() {
                    continue;
                }
                let aa = !force_crisp && path.rendering_mode().use_shape_antialiasing();
                sink.set_antialiasing(aa);
                let local_path = to_bez_path(path);
                let fill_flat = path
                    .fill()
                    .and_then(|_| flatten_curves_if_needed(&local_path, transform, 0.02));
                let fill_path = fill_flat.as_ref().unwrap_or(&local_path);
                let do_fill = |sink: &mut S| {
                    if let Some(fill) = path.fill() {
                        let b = path.data().bounds();
                        if b.width() <= 0.0 || b.height() <= 0.0 {
                            return;
                        }
                        if let Some((brush, brush_xform)) = to_brush(fill.paint(), fill.opacity()) {
                            let rule = match fill.rule() {
                                usvg::FillRule::NonZero => Fill::NonZero,
                                usvg::FillRule::EvenOdd => Fill::EvenOdd,
                            };
                            sink.fill(rule, transform, &brush, brush_xform, fill_path);
                        }
                    }
                };
                let do_stroke = |sink: &mut S| {
                    if let Some(stroke) = path.stroke() {
                        if let Some((brush, brush_xform)) =
                            to_brush(stroke.paint(), stroke.opacity())
                        {
                            let conv = to_stroke(stroke);
                            sink.stroke(&conv, transform, &brush, brush_xform, &local_path);
                        }
                    }
                };
                match path.paint_order() {
                    usvg::PaintOrder::FillAndStroke => {
                        do_fill(sink);
                        do_stroke(sink);
                    }
                    usvg::PaintOrder::StrokeAndFill => {
                        do_stroke(sink);
                        do_fill(sink);
                    }
                }
            }
            usvg::Node::Image(img) => {
                if !img.is_visible() {
                    continue;
                }
                if let usvg::ImageKind::SVG(sub_tree) = img.kind() {
                    render_group_to_sink(sink, sub_tree.root(), transform, true, force_crisp);
                }
            }
            usvg::Node::Text(text) => {
                render_group_to_sink(sink, text.flattened(), transform, false, force_crisp);
            }
        }
    }

    if needs_layer {
        sink.pop_layer();
    }
}

/// Check if any path in the group uses non-antialiased (`crispEdges` / `optimizeSpeed`) rendering.
fn group_has_crisp_edges(group: &usvg::Group) -> bool {
    for node in group.children() {
        match node {
            usvg::Node::Path(p)
                if p.is_visible() && !p.rendering_mode().use_shape_antialiasing() =>
            {
                return true;
            }
            usvg::Node::Group(g) if group_has_crisp_edges(g) => {
                return true;
            }
            usvg::Node::Image(img) if img.is_visible() => {
                if let usvg::ImageKind::SVG(sub) = img.kind() {
                    if group_has_crisp_edges(sub.root()) {
                        return true;
                    }
                }
            }
            usvg::Node::Text(t) if group_has_crisp_edges(t.flattened()) => {
                return true;
            }
            _ => {}
        }
    }
    false
}

/// Un-premultiply a buffer of premultiplied RGBA8 pixels in-place into straight RGBA8.
fn unpremultiply_rgba8_in_place(buf: &mut [u8]) {
    for px in buf.as_chunks_mut::<4>().0 {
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

/// Render a [`usvg::Tree`] on the CPU using `vello_cpu`, returning premultiplied RGBA8 bytes.
fn render_vello_cpu_premul(
    tree: &usvg::Tree,
    w: usize,
    h: usize,
    crisp: bool,
    bg: Option<[u8; 4]>,
) -> Result<Vec<u8>, RenderError> {
    if w == 0 || h == 0 || w > usize::from(u16::MAX) || h > usize::from(u16::MAX) {
        return Err(RenderError::Alloc);
    }
    let (w16, h16) = (w as u16, h as u16);
    let size = tree.size();
    let root_scale = Affine::scale_non_uniform(
        w as f64 / f64::from(size.width()),
        h as f64 / f64::from(size.height()),
    );

    let mut ctx = vello_cpu::RenderContext::new(w16, h16);
    if crisp {
        ctx.set_aliasing_threshold(Some(128));
    }
    render_group_to_sink(&mut ctx, tree.root(), root_scale, true, crisp);
    ctx.flush();

    let mut resources = vello_cpu::Resources::new();
    let mut pixmap = vello_cpu::Pixmap::new(w16, h16);
    let target_init = match bg {
        Some([r, g, b, a]) => vello_cpu::TargetInit::Clear(Color::from_rgba8(r, g, b, a)),
        None => vello_cpu::TargetInit::Clear(Color::TRANSPARENT),
    };
    ctx.render_with(
        &mut pixmap,
        &mut resources,
        vello_cpu::RasterizerSettings {
            target_init,
            ..Default::default()
        },
    );
    Ok(pixmap.data_as_u8_slice().to_vec())
}

#[cfg(not(target_arch = "wasm32"))]
mod gpu {
    use super::*;
    use std::future::Future;
    use std::sync::atomic::{AtomicU8, Ordering};
    use std::sync::{Arc, Mutex, OnceLock};
    use std::task::{Context, Poll, Waker};

    const BOX_DOWNSAMPLE_WGSL: &str = r#"
struct DownsampleParams {
    out_w: u32,
    out_h: u32,
    ss: u32,
    composite_white: u32,
}

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> out_pixels: array<u32>;
@group(0) @binding(2) var<uniform> params: DownsampleParams;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let ox = global_id.x;
    let oy = global_id.y;
    if ox >= params.out_w || oy >= params.out_h {
        return;
    }
    let ss = params.ss;
    let x0 = ox * ss;
    let y0 = oy * ss;
    var sum_rgb = vec3<f32>(0.0);
    var sum_a = 0.0;
    for (var dy = 0u; dy < ss; dy = dy + 1u) {
        let sy = i32(y0 + dy);
        for (var dx = 0u; dx < ss; dx = dx + 1u) {
            let sx = i32(x0 + dx);
            let p = textureLoad(src_tex, vec2<i32>(sx, sy), 0);
            sum_rgb += p.rgb * p.a;
            sum_a += p.a;
        }
    }
    let area_f = f32(ss * ss);
    let avg_a = sum_a / area_f;
    var rgba_out: vec4<f32>;
    if params.composite_white != 0u {
        let rgb = (sum_rgb + vec3<f32>(area_f - sum_a)) / area_f;
        rgba_out = vec4<f32>(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
    } else {
        var rgb = vec3<f32>(0.0);
        if avg_a > 1e-7 {
            rgb = clamp(sum_rgb / sum_a, vec3<f32>(0.0), vec3<f32>(1.0));
        }
        rgba_out = vec4<f32>(rgb, clamp(avg_a, 0.0, 1.0));
    }
    out_pixels[oy * params.out_w + ox] = pack4x8unorm(rgba_out);
}
"#;

    const RESIDUAL_WGSL: &str = r#"
struct ResidualParams {
    out_w: u32,
    out_h: u32,
    ss: u32,
    num_pixels: u32,
}

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var<storage, read> target_rgb: array<f32>;
@group(0) @binding(2) var<storage, read_write> partial_sums: array<f32>;
@group(0) @binding(3) var<uniform> params: ResidualParams;

var<workgroup> wg_sum: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {
    let tid = local_id.x;
    let total_threads = num_wg.x * 256u;
    let ss = params.ss;
    let area_f = f32(ss * ss);
    var local_err = 0.0;

    var idx = global_id.x;
    while idx < params.num_pixels {
        let ox = idx % params.out_w;
        let oy = idx / params.out_w;
        let x0 = ox * ss;
        let y0 = oy * ss;

        var sum_rgb = vec3<f32>(0.0);
        var sum_a = 0.0;
        for (var dy = 0u; dy < ss; dy = dy + 1u) {
            let sy = i32(y0 + dy);
            for (var dx = 0u; dx < ss; dx = dx + 1u) {
                let sx = i32(x0 + dx);
                let p = textureLoad(src_tex, vec2<i32>(sx, sy), 0);
                sum_rgb += p.rgb * p.a;
                sum_a += p.a;
            }
        }
        let avg = (sum_rgb + vec3<f32>(area_f - sum_a)) / area_f;
        let base = idx * 3u;
        let dr = avg.x - target_rgb[base];
        let dg = avg.y - target_rgb[base + 1u];
        let db = avg.z - target_rgb[base + 2u];
        local_err += dr * dr + dg * dg + db * db;

        idx += total_threads;
    }

    wg_sum[tid] = local_err;
    workgroupBarrier();

    for (var stride = 128u; stride > 0u; stride = stride >> 1u) {
        if tid < stride {
            wg_sum[tid] += wg_sum[tid + stride];
        }
        workgroupBarrier();
    }

    if tid == 0u {
        partial_sums[wg_id.x] = wg_sum[0];
    }
}
"#;

    const MAX_RESIDUAL_WORKGROUPS: u32 = 4096;

    fn u32s_to_bytes(vals: [u32; 4]) -> [u8; 16] {
        let mut out = [0u8; 16];
        for (i, v) in vals.into_iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn ensure_buf(
        device: &wgpu::Device,
        slot: &mut Option<(wgpu::Buffer, u64)>,
        required: u64,
        label: &str,
        usage: wgpu::BufferUsages,
    ) {
        if slot.as_ref().is_none_or(|(_, cap)| *cap < required) {
            let buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: required,
                usage,
                mapped_at_creation: false,
            });
            *slot = Some((buf, required));
        }
    }

    fn tex_layout_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
        wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        }
    }

    fn buf_layout_entry(binding: u32, ty: wgpu::BufferBindingType) -> wgpu::BindGroupLayoutEntry {
        wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }
    }

    struct DownsamplePass {
        bind_group_layout: wgpu::BindGroupLayout,
        pipeline: wgpu::ComputePipeline,
        params_buf: wgpu::Buffer,
        out_buf: Option<(wgpu::Buffer, u64)>,
    }

    impl DownsamplePass {
        fn new(device: &wgpu::Device) -> Self {
            let bind_group_layout =
                device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("inkvec_downsample_bgl"),
                    entries: &[
                        tex_layout_entry(0),
                        buf_layout_entry(1, wgpu::BufferBindingType::Storage { read_only: false }),
                        buf_layout_entry(2, wgpu::BufferBindingType::Uniform),
                    ],
                });
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("inkvec_downsample_layout"),
                bind_group_layouts: &[Some(&bind_group_layout)],
                immediate_size: 0,
            });
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("inkvec_box_downsample"),
                source: wgpu::ShaderSource::Wgsl(BOX_DOWNSAMPLE_WGSL.into()),
            });
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("inkvec_downsample_pipeline"),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some("main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
            let params_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("inkvec_downsample_params"),
                size: 16,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            Self {
                bind_group_layout,
                pipeline,
                params_buf,
                out_buf: None,
            }
        }
    }

    struct ResidualPass {
        bind_group_layout: wgpu::BindGroupLayout,
        pipeline: wgpu::ComputePipeline,
        params_buf: wgpu::Buffer,
        target_buf: Option<(wgpu::Buffer, u64)>,
        partial_buf: Option<(wgpu::Buffer, u64)>,
        cached_target_id: Option<u64>,
        target_scratch: Vec<u8>,
    }

    impl ResidualPass {
        fn new(device: &wgpu::Device) -> Self {
            let bind_group_layout =
                device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("inkvec_residual_bgl"),
                    entries: &[
                        tex_layout_entry(0),
                        buf_layout_entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
                        buf_layout_entry(2, wgpu::BufferBindingType::Storage { read_only: false }),
                        buf_layout_entry(3, wgpu::BufferBindingType::Uniform),
                    ],
                });
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("inkvec_residual_layout"),
                bind_group_layouts: &[Some(&bind_group_layout)],
                immediate_size: 0,
            });
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("inkvec_residual"),
                source: wgpu::ShaderSource::Wgsl(RESIDUAL_WGSL.into()),
            });
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("inkvec_residual_pipeline"),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some("main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
            let params_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("inkvec_residual_params"),
                size: 16,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            Self {
                bind_group_layout,
                pipeline,
                params_buf,
                target_buf: None,
                partial_buf: None,
                cached_target_id: None,
                target_scratch: Vec::new(),
            }
        }
    }

    struct CachedTarget {
        texture: wgpu::Texture,
        view: wgpu::TextureView,
        width: u32,
        height: u32,
    }

    struct VelloGpuContext {
        device: wgpu::Device,
        queue: wgpu::Queue,
        renderer: vello::Renderer,
        max_dim: u32,
        max_storage_binding: u64,
        target: Option<CachedTarget>,
        staging_buf: Option<(wgpu::Buffer, u64)>,
        downsample: DownsamplePass,
        residual: ResidualPass,
    }

    fn poll_once_ready<F: Future>(fut: F) -> Option<F::Output> {
        let waker = Waker::noop();
        let mut cx = Context::from_waker(waker);
        let mut fut = std::pin::pin!(fut);
        for _ in 0..10_000 {
            match fut.as_mut().poll(&mut cx) {
                Poll::Ready(val) => return Some(val),
                Poll::Pending => std::thread::yield_now(),
            }
        }
        None
    }

    impl VelloGpuContext {
        fn init() -> Option<Self> {
            let backends = wgpu::Backends::from_env().unwrap_or_default();
            let flags = wgpu::InstanceFlags::from_build_config().with_env();
            let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
                display: None,
                backends,
                flags,
                memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
                backend_options: wgpu::BackendOptions::from_env_or_default(),
            });

            let adapter = poll_once_ready(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
                ..Default::default()
            }))
            .and_then(Result::ok)
            .or_else(|| {
                poll_once_ready(wgpu::util::initialize_adapter_from_env_or_default(
                    &instance, None,
                ))
                .and_then(Result::ok)
            })?;

            let features = adapter.features();
            let limits = adapter.limits();
            let max_dim = limits.max_texture_dimension_2d;
            let maybe_features = wgpu::Features::CLEAR_TEXTURE | wgpu::Features::PIPELINE_CACHE;

            let (device, queue) =
                poll_once_ready(adapter.request_device(&wgpu::DeviceDescriptor {
                    label: Some("inkvec_vello_device"),
                    required_features: features & maybe_features,
                    required_limits: wgpu::Limits {
                        max_texture_dimension_2d: max_dim,
                        ..wgpu::Limits::default()
                    },
                    ..Default::default()
                }))?
                .ok()?;

            let renderer = vello::Renderer::new(
                &device,
                vello::RendererOptions {
                    use_cpu: false,
                    antialiasing_support: vello::AaSupport::area_only(),
                    num_init_threads: None,
                    pipeline_cache: None,
                },
            )
            .ok()?;

            let dev_limits = device.limits();
            let max_storage_binding = dev_limits
                .max_storage_buffer_binding_size
                .min(dev_limits.max_buffer_size);
            let downsample = DownsamplePass::new(&device);
            let residual = ResidualPass::new(&device);

            Some(Self {
                device,
                queue,
                renderer,
                max_dim,
                max_storage_binding,
                target: None,
                staging_buf: None,
                downsample,
                residual,
            })
        }

        fn ensure_target(&mut self, w: u32, h: u32) {
            if self
                .target
                .as_ref()
                .is_none_or(|t| t.width != w || t.height != h)
            {
                let texture = self.device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("inkvec_vello_target"),
                    size: wgpu::Extent3d {
                        width: w,
                        height: h,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    usage: wgpu::TextureUsages::STORAGE_BINDING
                        | wgpu::TextureUsages::TEXTURE_BINDING
                        | wgpu::TextureUsages::COPY_SRC,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    view_formats: &[],
                });
                let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
                self.target = Some(CachedTarget {
                    texture,
                    view,
                    width: w,
                    height: h,
                });
            }
        }

        fn ensure_staging(&mut self, required_size: u64) {
            ensure_buf(
                &self.device,
                &mut self.staging_buf,
                required_size,
                "inkvec_vello_staging",
                wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            );
        }

        fn map_read_staging(&self, size: u64, reader: impl FnOnce(&[u8])) -> Option<()> {
            let (staging, _) = self.staging_buf.as_ref()?;
            let slice = staging.slice(0..size);
            let status = Arc::new(AtomicU8::new(0));
            let status_clone = Arc::clone(&status);
            slice.map_async(wgpu::MapMode::Read, move |res| {
                status_clone.store(if res.is_ok() { 1 } else { 2 }, Ordering::Release);
            });
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
            if status.load(Ordering::Acquire) != 1 {
                return None;
            }
            let mapped = slice.get_mapped_range().ok()?;
            reader(&mapped);
            drop(mapped);
            staging.unmap();
            Some(())
        }

        fn render_scene(
            &mut self,
            scene: &vello::Scene,
            w: u32,
            h: u32,
            base_color: Color,
        ) -> Option<Vec<u8>> {
            if w == 0 || h == 0 || w > self.max_dim || h > self.max_dim {
                return None;
            }
            let unpadded_bytes_per_row = w * 4;
            let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
            let padded_bytes_per_row = unpadded_bytes_per_row.div_ceil(align) * align;
            let required_size = u64::from(padded_bytes_per_row) * u64::from(h);

            self.ensure_target(w, h);
            self.ensure_staging(required_size);
            let target = self.target.as_ref()?;
            let (staging, _) = self.staging_buf.as_ref()?;

            let params = vello::RenderParams {
                base_color,
                width: w,
                height: h,
                antialiasing_method: vello::AaConfig::Area,
            };
            self.renderer
                .render_to_texture(&self.device, &self.queue, scene, &target.view, &params)
                .ok()?;

            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("inkvec_vello_readback"),
                });
            encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: &target.texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: staging,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(padded_bytes_per_row),
                        rows_per_image: Some(h),
                    },
                },
                wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
            );
            self.queue.submit(Some(encoder.finish()));

            let out_len = (w as usize) * (h as usize) * 4;
            let mut out = vec![0u8; out_len];
            self.map_read_staging(required_size, |mapped| {
                if padded_bytes_per_row == unpadded_bytes_per_row {
                    out.copy_from_slice(&mapped[..out_len]);
                } else {
                    let row_len = unpadded_bytes_per_row as usize;
                    let stride = padded_bytes_per_row as usize;
                    for y in 0..(h as usize) {
                        let src_start = y * stride;
                        let dst_start = y * row_len;
                        out[dst_start..dst_start + row_len]
                            .copy_from_slice(&mapped[src_start..src_start + row_len]);
                    }
                }
            })?;
            Some(out)
        }

        fn render_scene_aa(
            &mut self,
            scene: &vello::Scene,
            out_w: u32,
            out_h: u32,
            ss: u32,
            base_color: Color,
            composite_white: bool,
        ) -> Option<Vec<u8>> {
            let hi_w = out_w.checked_mul(ss)?;
            let hi_h = out_h.checked_mul(ss)?;
            if hi_w == 0 || hi_h == 0 || hi_w > self.max_dim || hi_h > self.max_dim {
                return None;
            }
            let out_bytes = u64::from(out_w) * u64::from(out_h) * 4;
            if out_bytes > self.max_storage_binding {
                return None;
            }

            self.ensure_target(hi_w, hi_h);
            ensure_buf(
                &self.device,
                &mut self.downsample.out_buf,
                out_bytes,
                "inkvec_downsample_out",
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            );
            self.ensure_staging(out_bytes);

            let target = self.target.as_ref()?;
            let (out_buf, _) = self.downsample.out_buf.as_ref()?;
            let (staging, _) = self.staging_buf.as_ref()?;

            let params = vello::RenderParams {
                base_color,
                width: hi_w,
                height: hi_h,
                antialiasing_method: vello::AaConfig::Area,
            };
            self.renderer
                .render_to_texture(&self.device, &self.queue, scene, &target.view, &params)
                .ok()?;

            let uniform = u32s_to_bytes([out_w, out_h, ss, u32::from(composite_white)]);
            self.queue
                .write_buffer(&self.downsample.params_buf, 0, &uniform);

            let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("inkvec_downsample_bg"),
                layout: &self.downsample.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&target.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: out_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.downsample.params_buf.as_entire_binding(),
                    },
                ],
            });

            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("inkvec_downsample_encode"),
                });
            {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("inkvec_downsample_pass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&self.downsample.pipeline);
                cpass.set_bind_group(0, &bind_group, &[]);
                cpass.dispatch_workgroups(out_w.div_ceil(16), out_h.div_ceil(16), 1);
            }
            encoder.copy_buffer_to_buffer(out_buf, 0, staging, 0, out_bytes);
            self.queue.submit(Some(encoder.finish()));

            let mut out = vec![0u8; out_bytes as usize];
            self.map_read_staging(out_bytes, |mapped| {
                out.copy_from_slice(&mapped[..out_bytes as usize]);
            })?;
            Some(out)
        }

        fn upload_residual_target(
            &mut self,
            target_data: &[[f32; 3]],
            target_id: u64,
        ) -> Option<()> {
            let target_bytes = (target_data.len() as u64).checked_mul(12)?;
            if target_bytes == 0 || target_bytes > self.max_storage_binding {
                return None;
            }
            ensure_buf(
                &self.device,
                &mut self.residual.target_buf,
                target_bytes,
                "inkvec_residual_target",
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            );
            if target_id == 0 || self.residual.cached_target_id != Some(target_id) {
                self.residual.target_scratch.clear();
                self.residual.target_scratch.reserve(target_bytes as usize);
                for px in target_data {
                    for &c in px {
                        self.residual
                            .target_scratch
                            .extend_from_slice(&c.to_le_bytes());
                    }
                }
                let (target_buf, _) = self.residual.target_buf.as_ref()?;
                self.queue
                    .write_buffer(target_buf, 0, &self.residual.target_scratch);
                self.residual.cached_target_id = (target_id != 0).then_some(target_id);
            }
            Some(())
        }

        fn render_scene_residual(
            &mut self,
            scene: &vello::Scene,
            target_data: &[[f32; 3]],
            target_id: u64,
            out_w: u32,
            out_h: u32,
            ss: u32,
        ) -> Option<f64> {
            let hi_w = out_w.checked_mul(ss)?;
            let hi_h = out_h.checked_mul(ss)?;
            let num_pixels = out_w.checked_mul(out_h)?;
            if hi_w == 0
                || hi_h == 0
                || hi_w > self.max_dim
                || hi_h > self.max_dim
                || target_data.len() != num_pixels as usize
            {
                return None;
            }

            self.upload_residual_target(target_data, target_id)?;

            let num_wg = num_pixels.div_ceil(256).clamp(1, MAX_RESIDUAL_WORKGROUPS);
            let partial_bytes = u64::from(num_wg) * 4;
            self.ensure_target(hi_w, hi_h);
            ensure_buf(
                &self.device,
                &mut self.residual.partial_buf,
                partial_bytes,
                "inkvec_residual_partial",
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            );
            self.ensure_staging(partial_bytes);

            let target = self.target.as_ref()?;
            let (target_buf, _) = self.residual.target_buf.as_ref()?;
            let (partial_buf, _) = self.residual.partial_buf.as_ref()?;
            let (staging, _) = self.staging_buf.as_ref()?;

            let params = vello::RenderParams {
                base_color: Color::TRANSPARENT,
                width: hi_w,
                height: hi_h,
                antialiasing_method: vello::AaConfig::Area,
            };
            self.renderer
                .render_to_texture(&self.device, &self.queue, scene, &target.view, &params)
                .ok()?;

            let uniform = u32s_to_bytes([out_w, out_h, ss, num_pixels]);
            self.queue
                .write_buffer(&self.residual.params_buf, 0, &uniform);

            let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("inkvec_residual_bg"),
                layout: &self.residual.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&target.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: target_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: partial_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: self.residual.params_buf.as_entire_binding(),
                    },
                ],
            });

            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("inkvec_residual_encode"),
                });
            {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("inkvec_residual_pass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&self.residual.pipeline);
                cpass.set_bind_group(0, &bind_group, &[]);
                cpass.dispatch_workgroups(num_wg, 1, 1);
            }
            encoder.copy_buffer_to_buffer(partial_buf, 0, staging, 0, partial_bytes);
            self.queue.submit(Some(encoder.finish()));

            let mut rss = 0.0f64;
            self.map_read_staging(partial_bytes, |mapped| {
                for chunk in mapped[..partial_bytes as usize].as_chunks::<4>().0 {
                    let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    rss += f64::from(v);
                }
            })?;
            Some(rss)
        }
    }

    static GPU_CTX: OnceLock<Option<Mutex<VelloGpuContext>>> = OnceLock::new();

    fn build_scene(tree: &usvg::Tree, w: usize, h: usize) -> vello::Scene {
        let size = tree.size();
        let root_scale = Affine::scale_non_uniform(
            w as f64 / f64::from(size.width()),
            h as f64 / f64::from(size.height()),
        );
        let mut scene = vello::Scene::new();
        render_group_to_sink(&mut scene, tree.root(), root_scale, true, false);
        scene
    }

    pub(super) fn is_available() -> bool {
        GPU_CTX
            .get_or_init(|| VelloGpuContext::init().map(Mutex::new))
            .is_some()
    }

    pub(super) fn try_render_gpu_rgba8(
        tree: &usvg::Tree,
        w: usize,
        h: usize,
        bg: Option<[u8; 4]>,
    ) -> Option<Vec<u8>> {
        let mtx = GPU_CTX
            .get_or_init(|| VelloGpuContext::init().map(Mutex::new))
            .as_ref()?;
        let mut ctx = mtx.lock().ok()?;
        let scene = build_scene(tree, w, h);
        let base_color = match bg {
            Some([r, g, b, a]) => Color::from_rgba8(r, g, b, a),
            None => Color::TRANSPARENT,
        };
        ctx.render_scene(&scene, w as u32, h as u32, base_color)
    }

    pub(super) fn try_render_gpu_aa_rgba8(
        tree: &usvg::Tree,
        w: usize,
        h: usize,
        ss: usize,
        bg: Option<[u8; 4]>,
    ) -> Option<Vec<u8>> {
        let out_w = u32::try_from(w).ok()?;
        let out_h = u32::try_from(h).ok()?;
        let ss_u32 = u32::try_from(ss).ok()?;
        let hi_w = w.checked_mul(ss)?;
        let hi_h = h.checked_mul(ss)?;
        let mtx = GPU_CTX
            .get_or_init(|| VelloGpuContext::init().map(Mutex::new))
            .as_ref()?;
        let mut ctx = mtx.lock().ok()?;
        let scene = build_scene(tree, hi_w, hi_h);
        let base_color = match bg {
            Some([r, g, b, a]) => Color::from_rgba8(r, g, b, a),
            None => Color::TRANSPARENT,
        };
        ctx.render_scene_aa(&scene, out_w, out_h, ss_u32, base_color, false)
    }

    pub(super) fn try_render_gpu_residual(
        tree: &usvg::Tree,
        target: &[[f32; 3]],
        target_id: u64,
        w: usize,
        h: usize,
        ss: usize,
    ) -> Option<f64> {
        let out_w = u32::try_from(w).ok()?;
        let out_h = u32::try_from(h).ok()?;
        let ss_u32 = u32::try_from(ss).ok()?;
        let hi_w = w.checked_mul(ss)?;
        let hi_h = h.checked_mul(ss)?;
        let mtx = GPU_CTX
            .get_or_init(|| VelloGpuContext::init().map(Mutex::new))
            .as_ref()?;
        let mut ctx = mtx.lock().ok()?;
        let scene = build_scene(tree, hi_w, hi_h);
        ctx.render_scene_residual(&scene, target, target_id, out_w, out_h, ss_u32)
    }
}

/// Box-downsample a premultiplied `(w * ss) x (h * ss)` RGBA8 buffer into a `w x h` straight
/// (unpremultiplied) RGBA8 buffer.
pub(crate) fn box_downsample_premul_rgba8(
    premul: &[u8],
    w: usize,
    h: usize,
    ss: usize,
    opaque: bool,
) -> Vec<u8> {
    let hi_w = w * ss;
    let n = (ss * ss) as u64;
    let mut out = vec![0u8; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            let (mut sr, mut sg, mut sb, mut sa) = (0u64, 0u64, 0u64, 0u64);
            for dy in 0..ss {
                let row = ((y * ss + dy) * hi_w + x * ss) * 4;
                for dx in 0..ss {
                    let p = row + dx * 4;
                    sr += u64::from(premul[p]);
                    sg += u64::from(premul[p + 1]);
                    sb += u64::from(premul[p + 2]);
                    sa += u64::from(premul[p + 3]);
                }
            }
            let o = (y * w + x) * 4;
            if opaque {
                out[o] = ((sr + n / 2) / n).min(255) as u8;
                out[o + 1] = ((sg + n / 2) / n).min(255) as u8;
                out[o + 2] = ((sb + n / 2) / n).min(255) as u8;
                out[o + 3] = 255;
            } else if let Some(sa_nz) = std::num::NonZeroU64::new(sa) {
                let d = sa_nz.get();
                out[o] = ((sr * 255 + d / 2) / d).min(255) as u8;
                out[o + 1] = ((sg * 255 + d / 2) / d).min(255) as u8;
                out[o + 2] = ((sb * 255 + d / 2) / d).min(255) as u8;
                out[o + 3] = ((sa + n / 2) / n).min(255) as u8;
            }
        }
    }
    out
}

/// Whether the Vello GPU (`wgpu`) backend is available on this machine.
pub(crate) fn is_gpu_available() -> bool {
    #[cfg(not(target_arch = "wasm32"))]
    {
        gpu::is_available()
    }
    #[cfg(target_arch = "wasm32")]
    {
        false
    }
}

/// Check whether `tree` or `crisp` requires non-antialiased (`crispEdges`) rendering.
pub(crate) fn needs_crisp_edges(tree: &usvg::Tree, crisp: bool) -> bool {
    crisp || group_has_crisp_edges(tree.root())
}

/// Render a parsed [`usvg::Tree`] with Vello (GPU by default, with automatic CPU fallback)
/// into straight (unpremultiplied) RGBA8 bytes (`w * h * 4` bytes).
pub(crate) fn render_usvg_tree_rgba8(
    tree: &usvg::Tree,
    w: usize,
    h: usize,
    device: VelloDevice,
    crisp: bool,
    bg: Option<[u8; 4]>,
) -> Result<Vec<u8>, RenderError> {
    if w == 0 || h == 0 {
        return Err(RenderError::Alloc);
    }

    // Crisp non-antialiased rendering (`shape-rendering="crispEdges"`) requires per-pixel
    // coverage thresholding before compositing so adjacent shapes never blend into intermediate
    // colors. `vello_cpu` supports this natively via `set_aliasing_threshold(Some(128))`.
    let tree_needs_crisp = needs_crisp_edges(tree, crisp);

    #[cfg(not(target_arch = "wasm32"))]
    if device == VelloDevice::Gpu && !tree_needs_crisp {
        // Vello's GPU fine shader un-premultiplies RGB before storing to the target texture,
        // so `try_render_gpu_rgba8` already returns straight RGBA8.
        if let Some(rgba8) = gpu::try_render_gpu_rgba8(tree, w, h, bg) {
            return Ok(rgba8);
        }
    }

    // CPU fallback (or explicit CPU / crispEdges mode). `vello_cpu` outputs `PremulRgba8`.
    let mut premul = render_vello_cpu_premul(tree, w, h, tree_needs_crisp, bg)?;
    if bg.is_none_or(|b| b[3] < 255) {
        unpremultiply_rgba8_in_place(&mut premul);
    }
    Ok(premul)
}

/// Render a parsed [`usvg::Tree`] at `ss`x supersampled resolution (`w * ss` x `h * ss`)
/// and box-downsample to `w` x `h` straight RGBA8 bytes (`w * h * 4` bytes).
pub(crate) fn render_usvg_tree_aa_rgba8(
    tree: &usvg::Tree,
    w: usize,
    h: usize,
    ss: usize,
    device: VelloDevice,
    crisp: bool,
    bg: Option<[u8; 4]>,
) -> Result<Vec<u8>, RenderError> {
    if w == 0 || h == 0 || ss == 0 {
        return Err(RenderError::Alloc);
    }
    if ss == 1 {
        return render_usvg_tree_rgba8(tree, w, h, device, crisp, bg);
    }

    let tree_needs_crisp = needs_crisp_edges(tree, crisp);

    #[cfg(not(target_arch = "wasm32"))]
    if device == VelloDevice::Gpu && !tree_needs_crisp {
        if let Some(rgba8) = gpu::try_render_gpu_aa_rgba8(tree, w, h, ss, bg) {
            return Ok(rgba8);
        }
    }

    let hi_w = w.checked_mul(ss).ok_or(RenderError::Alloc)?;
    let hi_h = h.checked_mul(ss).ok_or(RenderError::Alloc)?;
    let premul = render_vello_cpu_premul(tree, hi_w, hi_h, tree_needs_crisp, bg)?;
    let opaque = bg.is_some_and(|b| b[3] == 255);
    Ok(box_downsample_premul_rgba8(&premul, w, h, ss, opaque))
}

/// Try computing the supersampled box-averaged white-composite squared error (`RSS`) on GPU.
pub(crate) fn try_render_gpu_residual(
    tree: &usvg::Tree,
    target: &[[f32; 3]],
    target_id: u64,
    w: usize,
    h: usize,
    ss: usize,
) -> Option<f64> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        gpu::try_render_gpu_residual(tree, target, target_id, w, h, ss)
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (tree, target, target_id, w, h, ss);
        None
    }
}
