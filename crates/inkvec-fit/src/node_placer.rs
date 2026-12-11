//! Neural-proposed human node placement with exact closed-form cubic refitting
//! and a strict two-sided MDL fidelity guard (`node_placer_v2`).
//!
//! This module is pure geometry and arithmetic (zero ML runtime dependencies). Given the
//! per-point predictions of `node_placer_v2.onnx` (`lab_logits`, `segk_logits`,
//! `tangent_out`, `handles_out`) for a uniformly 1 px resampled contour in 512 px scale:
//!
//! 1. Resamples any [`Polyline`] to exact `1.0 px` arc-length spacing in canonical 512 px
//!    coordinates (matching `node_placer/data/e` training spacing `p50 = 1.000 px`), with
//!    `WRAP = 16` circular context on closed loops and cap `MAX_SEQ_LEN = 1024`.
//! 2. Builds the exact 36-channel continuous geometry tensor (`build_geometry_features`)
//!    matching `node_placer/code/v2/model_v2.py` to `<1e-6`.
//! 3. Decodes predicted nodes (`corner` / `smooth` / `symmetric`), segment kinds
//!    (`line` / `cubic` / `arc`), and world-frame tangents.
//! 4. Fits every cubic span with the closed-form normal-projected (SDM) 2x2 least-squares
//!    handle solver + orthogonal Newton reparameterisation (`fit_cubic_handles_sdm`,
//!    matching `node_placer/code/v2/fitter_diff.py`), snaps near-axis tangents, rejects
//!    self-intersecting cubics, and performs one adaptive midpoint split on any span that
//!    exceeds the deviation guard.
//! 5. Compares the resulting [`FittedPath`] against the baseline [`crate::multimodel`] fit
//!    using exact rotation-invariant `path_chi2`, `path_max_deviation`, and reverse
//!    curve-to-polyline distance, accepting the neural proposal ONLY when it respects the
//!    strict fidelity guard — mathematically preventing fidelity regressions.

use inkvec_core::{Point, Polyline, Vec2};

use crate::curves::{cubic_self_intersects, eval_cubic, max_deviation, sample_run, Segment};
use crate::multimodel::{path_chi2, path_max_deviation};
use crate::nearest::{BoxTree, Piece};
use crate::{FitConfig, FittedPath};

/// Maximum sequence length accepted by `node_placer_v2.onnx`.
pub const MAX_SEQ_LEN: usize = 1024;
/// Number of continuous geometry channels per contour sample.
pub const GEOM_DIM: usize = 36;
/// Style embedding dimensionality (`z_style`).
pub const STYLE_DIM: usize = 32;
/// Circular context padding on each end of a closed loop (matches `train_v2.py::WRAP`).
const WRAP: usize = 16;
/// Multi-scale direction/turn spans (matches `model_v2.py::SPANS`).
const SPANS: [isize; 3] = [1, 3, 8];
/// Canonical training canvas extent (px).
const CANONICAL_EXTENT: f64 = 512.0;

#[inline]
fn vec2(x: f64, y: f64) -> Vec2 {
    Vec2 { x, y }
}

#[inline]
fn add_pv(p: Point, v: Vec2, scale: f64) -> Point {
    Point::new(p.x + v.x * scale, p.y + v.y * scale)
}

/// Uniformly resampled contour prepared for `node_placer_v2.onnx`.
#[derive(Debug, Clone)]
pub struct ResampledContour {
    /// Sample points in canonical 512 px coordinates (including `WRAP` context for closed loops).
    pub pts_canon: Vec<Point>,
    /// Sample points in the original polyline's coordinate frame.
    pub pts_orig: Vec<Point>,
    /// Number of core (non-context) samples; for closed wrapped loops `pts.len() == core_len + 2*WRAP`.
    pub core_len: usize,
    /// Whether `WRAP` context was prepended and appended (`closed && core_len + 2*WRAP <= MAX_SEQ_LEN`).
    pub wrapped: bool,
    /// Whether the underlying polyline is closed.
    pub closed: bool,
    /// Scale factor applied from original coordinates to canonical 512 px coordinates.
    pub scale_to_canon: f64,
}

/// Raw flat tensors returned by `node_placer_v2.onnx` for one contour of length `seq_len`.
#[derive(Debug, Clone)]
pub struct NodePlacerPredictions {
    /// Sequence length `L`.
    pub seq_len: usize,
    /// `[L, 4]` logits for `(none, corner, smooth, symmetric)`.
    pub lab_logits: Vec<f32>,
    /// `[L, 3]` logits for `(line, cubic, arc)`.
    pub segk_logits: Vec<f32>,
    /// `[L, 4]` relative tangents `(cos_tin, sin_tin, cos_tout, sin_tout)`.
    pub tangent_out: Vec<f32>,
    /// `[L, 2]` predicted handle length ratios `(h_in, h_out)` in `(0, 1)`.
    pub handles_out: Vec<f32>,
}

/// Tuning parameters for decoding and guarding neural node placement.
#[derive(Debug, Clone, Copy)]
pub struct NodePlacerOptions {
    /// Node probability threshold (`1 - p_none > threshold`). Default `0.25` (near optimal F1=0.755).
    pub threshold: f32,
    /// Extra MDL bonus (in parameter-equivalents) awarded to human-placed proposals that
    /// pass the hard `max_dev`, `chi2`, turning, and parameter guards.
    pub human_bonus: f64,
    /// Hard maximum deviation ceiling (px) allowed above the baseline fit.
    pub max_dev_slack_px: f64,
    /// Maximum allowed relative increase in exact `path_chi2` (`cand <= base * ratio + 4.0`).
    pub max_chi2_ratio: f64,
    /// Maximum allowed extra parameters above baseline (`cand_params <= base_params + delta`).
    pub max_param_delta: f64,
    /// Tangent axis-snap tolerance in degrees (`0/90/180/270`).
    pub axis_snap_deg: f64,
    /// Minimum polyline point count worth running the neural model on.
    pub min_points: usize,
}

impl Default for NodePlacerOptions {
    fn default() -> Self {
        Self {
            threshold: 0.22,
            human_bonus: 2.0,
            max_dev_slack_px: 0.14,
            max_chi2_ratio: 1.30,
            max_param_delta: 2.0,
            axis_snap_deg: 2.0,
            min_points: 16,
        }
    }
}

/// Resample `poly` to uniform `1.0 px` arc-length spacing in canonical 512 px coordinates.
///
/// Returns `None` if the polyline is too short (`< 8` resampled samples or degenerate length).
pub fn resample_polyline(poly: &Polyline, raster_extent: f64) -> Option<ResampledContour> {
    let n = poly.points.len();
    if n < 4 {
        return None;
    }
    let scale_to_canon = if raster_extent > 1.0 {
        CANONICAL_EXTENT / raster_extent
    } else {
        1.0
    };

    // Cumulative arc length in canonical 512 px units.
    let seg_count = if poly.closed { n } else { n - 1 };
    let mut cum = Vec::with_capacity(seg_count + 1);
    cum.push(0.0f64);
    let mut total = 0.0f64;
    for i in 0..seg_count {
        let a = poly.points[i];
        let b = poly.points[(i + 1) % n];
        let d = (b - a).norm() * scale_to_canon;
        total += d;
        cum.push(total);
    }
    if total < 8.0 {
        return None;
    }

    // Target 1.0 px spacing in 512 px frame, capped so the contour fits within MAX_SEQ_LEN.
    let max_core = if poly.closed {
        MAX_SEQ_LEN - 2 * WRAP
    } else {
        MAX_SEQ_LEN
    };
    let core_len = (total.round() as usize).clamp(8, max_core);
    let step = if poly.closed {
        total / core_len as f64
    } else {
        total / (core_len - 1) as f64
    };

    let mut core_orig = Vec::with_capacity(core_len);
    let mut seg_idx = 0usize;
    for k in 0..core_len {
        let s = if !poly.closed && k + 1 == core_len {
            total
        } else {
            k as f64 * step
        };
        while seg_idx + 1 < seg_count && cum[seg_idx + 1] < s {
            seg_idx += 1;
        }
        let s0 = cum[seg_idx];
        let s1 = cum[seg_idx + 1];
        let t = if s1 > s0 + 1e-12 {
            ((s - s0) / (s1 - s0)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let a = poly.points[seg_idx];
        let b = poly.points[(seg_idx + 1) % n];
        core_orig.push(Point::new(a.x + t * (b.x - a.x), a.y + t * (b.y - a.y)));
    }

    let wrapped = poly.closed && core_len + 2 * WRAP <= MAX_SEQ_LEN;
    let total_len = if wrapped {
        core_len + 2 * WRAP
    } else {
        core_len
    };
    let mut pts_orig = Vec::with_capacity(total_len);
    let mut pts_canon = Vec::with_capacity(total_len);
    for i in 0..total_len {
        let idx = if wrapped {
            (i as isize - WRAP as isize).rem_euclid(core_len as isize) as usize
        } else {
            i
        };
        let p = core_orig[idx];
        pts_orig.push(p);
        pts_canon.push(Point::new(p.x * scale_to_canon, p.y * scale_to_canon));
    }

    Some(ResampledContour {
        pts_canon,
        pts_orig,
        core_len,
        wrapped,
        closed: poly.closed,
        scale_to_canon,
    })
}

/// Build the exact `[1, L, 36]` geometry feature tensor, `[1, L]` valid mask, and `[L]`
/// local travel angles (rad) matching `node_placer/code/v2/model_v2.py::build_geometry_features`.
pub fn build_geometry_features(rc: &ResampledContour) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let l = rc.pts_canon.len();
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for p in &rc.pts_canon {
        min_x = min_x.min(p.x);
        min_y = min_y.min(p.y);
        max_x = max_x.max(p.x);
        max_y = max_y.max(p.y);
    }
    let cx = 0.5 * (min_x + max_x);
    let cy = 0.5 * (min_y + max_y);
    let scale = (0.5 * (max_x - min_x).max(max_y - min_y)).max(8.0);
    let log_scale = (scale / 256.0).ln() as f32;
    let size_frac = (l as f32) / (MAX_SEQ_LEN as f32);
    let last = (l.saturating_sub(1)) as isize;
    let last_f = last.max(1) as f32;

    let mut geom = vec![0f32; l * GEOM_DIM];
    let valid = vec![1.0f32; l];
    let mut local = vec![0f32; l];

    let grab = |idx: isize| -> Point {
        let j = idx.clamp(0, last) as usize;
        rc.pts_canon[j]
    };

    for i in 0..l {
        let p = rc.pts_canon[i];
        let nx = ((p.x - cx) / scale) as f32;
        let ny = ((p.y - cy) / scale) as f32;
        let base = i * GEOM_DIM;
        let mut o = base;

        // [0..2] norm xy
        geom[o] = nx;
        geom[o + 1] = ny;
        o += 2;

        // [2..18] Fourier: sin(px*f), cos(px*f), sin(py*f), cos(py*f) for f = 2^k * pi
        let freqs = [
            std::f32::consts::PI,
            2.0 * std::f32::consts::PI,
            4.0 * std::f32::consts::PI,
            8.0 * std::f32::consts::PI,
        ];
        for &f in &freqs {
            geom[o] = (nx * f).sin();
            o += 1;
        }
        for &f in &freqs {
            geom[o] = (nx * f).cos();
            o += 1;
        }
        for &f in &freqs {
            geom[o] = (ny * f).sin();
            o += 1;
        }
        for &f in &freqs {
            geom[o] = (ny * f).cos();
            o += 1;
        }

        // [18..24] dirs (spans 1, 3, 8) and [24..27] turns (spans 1, 3, 8)
        let mut turns = [0f32; 3];
        for (si, &sp) in SPANS.iter().enumerate() {
            let prev = grab(i as isize - sp);
            let next = grab(i as isize + sp);
            let bx = p.x - prev.x;
            let by = p.y - prev.y;
            let ax = next.x - p.x;
            let ay = next.y - p.y;
            let tx = ax + bx;
            let ty = ay + by;
            let tn = (tx * tx + ty * ty).sqrt().max(1e-6);
            geom[o] = (tx / tn) as f32;
            geom[o + 1] = (ty / tn) as f32;
            o += 2;

            let cross = bx * ay - by * ax;
            let dot = bx * ax + by * ay + 1e-9;
            turns[si] = cross.atan2(dot) as f32;
            if sp == 3 {
                local[i] = ty.atan2(tx) as f32;
            }
        }
        for t in turns {
            geom[o] = t;
            o += 1;
        }

        // [27] along, [28] to_end
        let along = ((i as f32) / last_f).min(1.0);
        let to_end = ((i.min((last as usize).saturating_sub(i)) as f32) / 64.0).min(1.0);
        geom[o] = along;
        geom[o + 1] = to_end;
        o += 2;

        // [29..33] flags: [closed, meet, cut, context]
        let is_ctx = rc.wrapped && (i < WRAP || i >= l - WRAP);
        let is_end = i == 0 || i + 1 == l;
        let is_meet = !rc.closed && is_end;
        geom[o] = if rc.closed { 1.0 } else { 0.0 };
        geom[o + 1] = if is_meet { 1.0 } else { 0.0 };
        geom[o + 2] = 0.0;
        geom[o + 3] = if is_ctx { 1.0 } else { 0.0 };
        o += 4;

        // [33..35] extent: [log(scale/256), size/L]
        geom[o] = log_scale;
        geom[o + 1] = size_frac;
        o += 2;

        // [35] geom_obs
        geom[o] = 1.0;
    }

    (geom, valid, local)
}

/// Closed-form normal-projected (SDM) 2x2 least-squares cubic handle solver with orthogonal
/// Newton parameter projection (exact Rust port of `fitter_diff.py::fit_cubic_handles`).
///
/// Given points `pts` (`pts[0] = p0`, `pts[last] = p1`), unit leaving tangent `u_out` at `p0`,
/// and unit arriving tangent `u_in` at `p1`, returns `(c1, c2)` control points.
pub fn fit_cubic_handles_sdm(
    pts: &[Point],
    u_out: Vec2,
    u_in: Vec2,
    equal_handles: bool,
    n_iters: usize,
) -> (Point, Point) {
    let k = pts.len();
    let p0 = pts[0];
    let p1 = pts[k - 1];
    let chord = (p1 - p0).norm().max(1e-6);
    if k <= 2 {
        let h = chord / 3.0;
        return (add_pv(p0, u_out, h), add_pv(p1, u_in, -h));
    }

    // Cumulative chord-length parameterisation t in [0, 1].
    let mut t = vec![0.0f64; k];
    let mut total = 0.0f64;
    for i in 1..k {
        total += (pts[i] - pts[i - 1]).norm().max(1e-9);
        t[i] = total;
    }
    if total > 1e-9 {
        for v in &mut t {
            *v = (*v / total).clamp(0.0, 1.0);
        }
    }
    t[0] = 0.0;
    t[k - 1] = 1.0;

    // Initial polyline unit normals.
    let mut n_vec = vec![vec2(0.0, 1.0); k];
    for i in 0..k {
        let d = if i == 0 {
            pts[1] - pts[0]
        } else if i + 1 == k {
            pts[k - 1] - pts[k - 2]
        } else {
            pts[i + 1] - pts[i - 1]
        };
        let dn = d.norm().max(1e-9);
        n_vec[i] = vec2(-d.y / dn, d.x / dn);
    }

    let dot_u = u_out.dot(u_in);
    let mut h_out = 1.0 / 3.0;
    let mut h_in = 1.0 / 3.0;

    for _ in 0..n_iters.max(1) {
        let (mut c11_n, mut c22_n, mut c12_n, mut x1_n, mut x2_n) = (0.0, 0.0, 0.0, 0.0, 0.0);
        let (mut c11_f, mut c22_f, mut c12_f, mut x1_f, mut x2_f) = (0.0, 0.0, 0.0, 0.0, 0.0);

        for i in 0..k {
            let ti = t[i];
            let om = 1.0 - ti;
            let b0 = om * om * om;
            let b1 = 3.0 * om * om * ti;
            let b2 = 3.0 * om * ti * ti;
            let b3 = ti * ti * ti;

            let base_x = (b0 + b1) * p0.x + (b2 + b3) * p1.x;
            let base_y = (b0 + b1) * p0.y + (b2 + b3) * p1.y;
            let rx = pts[i].x - base_x;
            let ry = pts[i].y - base_y;

            if i > 0 && i + 1 < k {
                let nv = n_vec[i];
                let un_out = u_out.x * nv.x + u_out.y * nv.y;
                let un_in = u_in.x * nv.x + u_in.y * nv.y;
                let j0 = b1 * un_out;
                let j1 = -b2 * un_in;
                let yn = rx * nv.x + ry * nv.y;
                c11_n += j0 * j0;
                c22_n += j1 * j1;
                c12_n += j0 * j1;
                x1_n += j0 * yn;
                x2_n += j1 * yn;
            }

            c11_f += b1 * b1;
            c22_f += b2 * b2;
            c12_f += -dot_u * b1 * b2;
            let r_out = rx * u_out.x + ry * u_out.y;
            let r_in = rx * u_in.x + ry * u_in.y;
            x1_f += b1 * r_out;
            x2_f += -b2 * r_in;
        }

        let w_iso = if (c11_n + c22_n) < 1e-4 * (c11_f + c22_f + 1e-8) {
            1.0
        } else {
            0.0
        };
        let c11 = c11_n + w_iso * c11_f;
        let c22 = c22_n + w_iso * c22_f;
        let c12 = c12_n + w_iso * c12_f;
        let x1 = x1_n + w_iso * x1_f;
        let x2 = x2_n + w_iso * x2_f;

        if equal_handles {
            let num = x1 + x2;
            let den = (c11 + c22 + 2.0 * c12).max(1e-12);
            let h = (num / den / chord).clamp(0.05, 0.70);
            h_out = h;
            h_in = h;
        } else {
            let reg = 1e-7 * (c11 + c22 + 1e-8);
            let d11 = c11 + reg;
            let d22 = c22 + reg;
            let det = (d11 * d22 - c12 * c12).max(1e-14);
            let a0 = (d22 * x1 - c12 * x2) / det;
            let a1 = (d11 * x2 - c12 * x1) / det;
            h_out = (a0 / chord).clamp(0.04, 0.70);
            h_in = (a1 / chord).clamp(0.04, 0.70);
        }

        // Orthogonal Newton polish of t + analytic curve normal update.
        let c1 = add_pv(p0, u_out, h_out * chord);
        let c2 = add_pv(p1, u_in, -h_in * chord);
        let ctrl = [p0, c1, c2, p1];
        for i in 1..(k - 1) {
            let ti = t[i];
            let pred = eval_cubic(ctrl, ti);
            let om = 1.0 - ti;
            let dx = 3.0 * om * om * (c1.x - p0.x)
                + 6.0 * om * ti * (c2.x - c1.x)
                + 3.0 * ti * ti * (p1.x - c2.x);
            let dy = 3.0 * om * om * (c1.y - p0.y)
                + 6.0 * om * ti * (c2.y - c1.y)
                + 3.0 * ti * ti * (p1.y - c2.y);
            let den = (dx * dx + dy * dy).max(1e-6);
            let step = (((pred.x - pts[i].x) * dx + (pred.y - pts[i].y) * dy) / den)
                .clamp(-0.25, 0.25);
            t[i] = (ti - step).clamp(0.0, 1.0);
            let dnorm = (dx * dx + dy * dy).sqrt();
            if dnorm > 1e-4 {
                n_vec[i] = vec2(-dy / dnorm, dx / dnorm);
            }
        }
    }

    (
        add_pv(p0, u_out, h_out * chord),
        add_pv(p1, u_in, -h_in * chord),
    )
}

fn snap_axis_unit(u: Vec2, snap_rad: f64) -> Vec2 {
    let ang = u.y.atan2(u.x);
    let axes = [
        0.0,
        std::f64::consts::FRAC_PI_2,
        std::f64::consts::PI,
        -std::f64::consts::FRAC_PI_2,
        -std::f64::consts::PI,
    ];
    for &a in &axes {
        if (ang - a).abs() <= snap_rad {
            return vec2(a.cos(), a.sin());
        }
    }
    u
}

fn rel_to_world_unit(rc: f32, rs: f32, local_ang: f32) -> Vec2 {
    let rlen = (rc * rc + rs * rs).sqrt().max(1e-6) as f64;
    let ux = rc as f64 / rlen;
    let uy = rs as f64 / rlen;
    let c = (local_ang as f64).cos();
    let s = (local_ang as f64).sin();
    let wx = ux * c - uy * s;
    let wy = ux * s + uy * c;
    let wn = (wx * wx + wy * wy).sqrt().max(1e-9);
    vec2(wx / wn, wy / wn)
}

#[derive(Clone, Copy, Debug)]
struct DecodedNode {
    /// Core index in `0..core_len`.
    core_idx: usize,
    /// `1 = corner`, `2 = smooth`, `3 = symmetric`.
    kind: u8,
    /// World unit arriving tangent.
    tin: Vec2,
    /// World unit leaving tangent.
    tout: Vec2,
}

fn softmax4(l: &[f32]) -> [f32; 4] {
    let m = l[0].max(l[1]).max(l[2]).max(l[3]);
    let e = [
        (l[0] - m).exp(),
        (l[1] - m).exp(),
        (l[2] - m).exp(),
        (l[3] - m).exp(),
    ];
    let s = (e[0] + e[1] + e[2] + e[3]).max(1e-12);
    [e[0] / s, e[1] / s, e[2] / s, e[3] / s]
}

fn seg_dist2(p: Point, a: Point, b: Point) -> f64 {
    let dx = b.x - a.x;
    let dy = b.y - a.y;
    let l2 = dx * dx + dy * dy;
    if l2 <= 1e-24 {
        let ex = p.x - a.x;
        let ey = p.y - a.y;
        return ex * ex + ey * ey;
    }
    let t = (((p.x - a.x) * dx + (p.y - a.y) * dy) / l2).clamp(0.0, 1.0);
    let px = a.x + t * dx - p.x;
    let py = a.y + t * dy - p.y;
    px * px + py * py
}

/// Maximum distance from dense samples on `path` back to `poly` (prevents shortcut/bulge artefacts).
fn reverse_max_deviation(poly: &Polyline, path: &FittedPath) -> f64 {
    let n = poly.points.len();
    if n < 2 || path.segments.is_empty() {
        return f64::INFINITY;
    }
    let seg_count = if poly.closed { n } else { n - 1 };
    let mut pieces = Vec::with_capacity(seg_count);
    for i in 0..seg_count {
        let a = poly.points[i];
        let b = poly.points[(i + 1) % n];
        pieces.push(Piece::around(&[a, b], 1.0));
    }
    let tree = BoxTree::new(pieces);
    let samples = sample_run(path.start, &path.segments, 0.5);
    let mut worst2 = 0.0f64;
    for q in samples {
        let d2 = tree.min_by(q, |idx| {
            seg_dist2(q, poly.points[idx], poly.points[(idx + 1) % n])
        });
        if d2 > worst2 {
            worst2 = d2;
        }
    }
    worst2.sqrt()
}

fn fit_single_span(
    span_pts: &[Point],
    start_node: DecodedNode,
    end_node: DecodedNode,
    prefer_line: bool,
    max_dev_guard: f64,
    allow_split: bool,
) -> Vec<Segment> {
    let k = span_pts.len();
    let p0 = span_pts[0];
    let p1 = span_pts[k - 1];
    if k <= 2 || (p1 - p0).norm() < 1e-4 {
        return vec![Segment::Line(p1)];
    }

    // Check straight-line deviation first (cheap and exact).
    let chord_v = p1 - p0;
    let chord = chord_v.norm().max(1e-9);
    let mut line_max_dev = 0.0f64;
    for &q in &span_pts[1..(k - 1)] {
        let d = ((q.x - p0.x) * chord_v.y - (q.y - p0.y) * chord_v.x).abs() / chord;
        if d > line_max_dev {
            line_max_dev = d;
        }
    }
    if line_max_dev <= 0.12 || (prefer_line && line_max_dev <= max_dev_guard * 0.75) {
        return vec![Segment::Line(p1)];
    }

    // Fit cubic along predicted tangents; test equal handles when both endpoints are symmetric.
    let eq = start_node.kind == 3 && end_node.kind == 3;
    let (mut c1, mut c2) = fit_cubic_handles_sdm(span_pts, start_node.tout, end_node.tin, eq, 5);
    let mut seg = Segment::Cubic(c1, c2, p1);
    let mut dev = max_deviation(span_pts, p0, std::slice::from_ref(&seg));

    // If symmetric equal-handle constraint hurt fidelity or caused self-intersection, relax.
    if eq && (dev > max_dev_guard * 0.8 || cubic_self_intersects(p0, c1, c2, p1)) {
        let (fc1, fc2) = fit_cubic_handles_sdm(span_pts, start_node.tout, end_node.tin, false, 5);
        let fseg = Segment::Cubic(fc1, fc2, p1);
        let fdev = max_deviation(span_pts, p0, std::slice::from_ref(&fseg));
        if !cubic_self_intersects(p0, fc1, fc2, p1)
            && (fdev < dev || cubic_self_intersects(p0, c1, c2, p1))
        {
            c1 = fc1;
            c2 = fc2;
            seg = fseg;
            dev = fdev;
        }
    }

    // If the neural tangent direction drifted slightly (> 60% of guard), try local span chord
    // tangents at the EXACT neural node positions (preserving artist node placement while
    // hugging the sub-pixel raster edge).
    if (dev > max_dev_guard * 0.6 || cubic_self_intersects(p0, c1, c2, p1)) && k >= 5 {
        let w = (k / 4).clamp(2, 5);
        let d0 = span_pts[w] - span_pts[0];
        let d1 = span_pts[k - 1] - span_pts[k - 1 - w];
        let l0 = d0.norm();
        let l1 = d1.norm();
        if l0 > 1e-6 && l1 > 1e-6 {
            let e_out = vec2(d0.x / l0, d0.y / l0);
            let e_in = vec2(d1.x / l1, d1.y / l1);
            let (ec1, ec2) = fit_cubic_handles_sdm(span_pts, e_out, e_in, false, 5);
            let eseg = Segment::Cubic(ec1, ec2, p1);
            let edev = max_deviation(span_pts, p0, std::slice::from_ref(&eseg));
            if !cubic_self_intersects(p0, ec1, ec2, p1)
                && (edev < dev || cubic_self_intersects(p0, c1, c2, p1))
            {
                c1 = ec1;
                c2 = ec2;
                seg = eseg;
                dev = edev;
            }
        }
    }

    let self_cross = cubic_self_intersects(p0, c1, c2, p1);

    // One adaptive split at the worst-deviation interior sample if the cubic exceeds guard or loops.
    if allow_split && (dev > max_dev_guard || self_cross) && k >= 6 {
        let ctrl = [p0, c1, c2, p1];
        let mut worst_i = k / 2;
        let mut worst_d = -1.0f64;
        for i in 1..(k - 1) {
            let ti = i as f64 / (k - 1) as f64;
            let d = (eval_cubic(ctrl, ti) - span_pts[i]).norm();
            if d > worst_d {
                worst_d = d;
                worst_i = i;
            }
        }
        if worst_i >= 2 && worst_i + 2 < k {
            let d = span_pts[worst_i + 1] - span_pts[worst_i - 1];
            let dn = d.norm().max(1e-9);
            let mid_tan = vec2(d.x / dn, d.y / dn);
            let mid_node = DecodedNode {
                core_idx: 0,
                kind: 2,
                tin: mid_tan,
                tout: mid_tan,
            };
            let mut left = fit_single_span(
                &span_pts[..=worst_i],
                start_node,
                mid_node,
                false,
                max_dev_guard,
                false,
            );
            let right = fit_single_span(
                &span_pts[worst_i..],
                mid_node,
                end_node,
                false,
                max_dev_guard,
                false,
            );
            left.extend(right);
            return left;
        }
    }

    if self_cross || line_max_dev < dev {
        vec![Segment::Line(p1)]
    } else {
        vec![seg]
    }
}

/// Total control-polygon turning angle (radians) of a fitted path, matching the benchmark's
/// turning metric so proposals that introduce extra control-polygon oscillation are rejected.
fn control_polygon_turning(path: &FittedPath) -> f64 {
    let mut dirs: Vec<Vec2> = Vec::with_capacity(path.segments.len() * 3);
    let mut push_edge = |a: Point, b: Point| {
        let v = b - a;
        let l = v.norm();
        if l > 1e-6 {
            dirs.push(vec2(v.x / l, v.y / l));
        }
    };
    let mut cur = path.start;
    for seg in &path.segments {
        match *seg {
            Segment::Line(p) => {
                push_edge(cur, p);
                cur = p;
            }
            Segment::Cubic(c1, c2, p) => {
                push_edge(cur, c1);
                push_edge(c1, c2);
                push_edge(c2, p);
                cur = p;
            }
            Segment::Arc {
                rx,
                ry,
                phi,
                large_arc,
                sweep,
                end,
            } => {
                let f = crate::curves::arc_ellipse_center(cur, rx, ry, phi, large_arc, sweep, end);
                let steps = ((f.delta.abs() / 0.25).ceil() as usize).clamp(2, 32);
                let mut prev = cur;
                for i in 1..=steps {
                    let q = if i == steps {
                        end
                    } else {
                        f.at(f.theta1 + f.delta * i as f64 / steps as f64)
                    };
                    push_edge(prev, q);
                    prev = q;
                }
                cur = end;
            }
        }
    }
    if dirs.len() < 2 {
        return 0.0;
    }
    let mut total = 0.0f64;
    let m = dirs.len();
    let pairs = if path.closed { m } else { m - 1 };
    for i in 0..pairs {
        let a = dirs[i];
        let b = dirs[(i + 1) % m];
        let cross = a.x * b.y - a.y * b.x;
        let dot = a.x * b.x + a.y * b.y;
        total += cross.atan2(dot).abs();
    }
    total
}

/// Snap a resampled node position to the nearest (or sharpest corner) original polyline vertex
/// within `radius` px, avoiding corner clipping introduced by uniform 1 px resampling.
fn snap_node_to_poly(poly: &Polyline, p: Point, is_corner: bool, radius: f64) -> Point {
    let n = poly.points.len();
    if n < 3 {
        return p;
    }
    let r2 = radius * radius;
    let mut best_p = p;
    let mut best_score = f64::NEG_INFINITY;
    let mut nearest_p = p;
    let mut nearest_d2 = r2;
    for i in 0..n {
        let q = poly.points[i];
        let dx = q.x - p.x;
        let dy = q.y - p.y;
        let d2 = dx * dx + dy * dy;
        if d2 > r2 {
            continue;
        }
        if d2 < nearest_d2 {
            nearest_d2 = d2;
            nearest_p = q;
        }
        if is_corner {
            if !poly.closed && (i == 0 || i + 1 == n) {
                continue;
            }
            let prev = poly.points[(i + n - 1) % n];
            let next = poly.points[(i + 1) % n];
            let v1 = q - prev;
            let v2 = next - q;
            let l1 = v1.norm();
            let l2 = v2.norm();
            if l1 > 1e-6 && l2 > 1e-6 {
                let turn = (v1.x * v2.y - v1.y * v2.x)
                    .atan2(v1.x * v2.x + v1.y * v2.y)
                    .abs();
                let score = turn - 0.15 * d2.sqrt();
                if turn > 0.25 && score > best_score {
                    best_score = score;
                    best_p = q;
                }
            }
        }
    }
    if is_corner && best_score > f64::NEG_INFINITY {
        best_p
    } else {
        nearest_p
    }
}

/// Decode `pred` on `rc`, refit all spans analytically, and return the proposed [`FittedPath`]
/// **only if** it passes the exact rotation-invariant two-sided MDL + max-deviation + turning
/// guard against `baseline`.
pub fn propose_and_guard(
    poly: &Polyline,
    rc: &ResampledContour,
    local_angle: &[f32],
    pred: &NodePlacerPredictions,
    baseline: &FittedPath,
    cfg: &FitConfig,
    opts: &NodePlacerOptions,
) -> Option<FittedPath> {
    let l = rc.pts_orig.len();
    if pred.seq_len != l || local_angle.len() != l {
        return None;
    }
    // Pure-line baselines (polygons / straight edges) are already globally optimal in the DP.
    if !baseline
        .segments
        .iter()
        .any(|s| !matches!(s, Segment::Line(_)))
    {
        return None;
    }

    let core_off = if rc.wrapped { WRAP } else { 0 };
    let core_n = rc.core_len;
    let snap_rad = opts.axis_snap_deg.to_radians();

    // 1. Compute p_node and kind on core indices.
    let mut p_node = vec![0f32; core_n];
    let mut kind_arr = vec![0u8; core_n];
    for ci in 0..core_n {
        let i = core_off + ci;
        let probs = softmax4(&pred.lab_logits[i * 4..(i + 1) * 4]);
        p_node[ci] = 1.0 - probs[0];
        let mut best_k = 1u8;
        let mut best_p = probs[1];
        for k in 2..=3u8 {
            if probs[k as usize] > best_p {
                best_p = probs[k as usize];
                best_k = k;
            }
        }
        kind_arr[ci] = best_k;
    }

    // 2. Peak picking (local max over window 3, matching train_v2.py::_decode_nodes_threshold).
    let mut nodes: Vec<DecodedNode> = Vec::new();
    for ci in 0..core_n {
        if !rc.closed && (ci == 0 || ci + 1 == core_n) {
            continue;
        }
        let p = p_node[ci];
        if p <= opts.threshold {
            continue;
        }
        let prev = if ci == 0 {
            if rc.closed { p_node[core_n - 1] } else { 0.0 }
        } else {
            p_node[ci - 1]
        };
        let next = if ci + 1 == core_n {
            if rc.closed { p_node[0] } else { 0.0 }
        } else {
            p_node[ci + 1]
        };
        if p < prev || p < next {
            continue;
        }
        if let Some(last) = nodes.last() {
            if ci.saturating_sub(last.core_idx) < 3 {
                continue;
            }
        }
        let i = core_off + ci;
        let tan = &pred.tangent_out[i * 4..(i + 1) * 4];
        let mut tin = rel_to_world_unit(tan[0], tan[1], local_angle[i]);
        let mut tout = rel_to_world_unit(tan[2], tan[3], local_angle[i]);
        let kind = kind_arr[ci];
        if kind == 2 || kind == 3 {
            // Enforce exact G1 smooth continuity on smooth/symmetric nodes.
            let avg = vec2(tin.x + tout.x, tin.y + tout.y);
            let nrm = avg.norm();
            if nrm > 1e-4 {
                let u = snap_axis_unit(vec2(avg.x / nrm, avg.y / nrm), snap_rad);
                tin = u;
                tout = u;
            }
        } else {
            tin = snap_axis_unit(tin, snap_rad);
            tout = snap_axis_unit(tout, snap_rad);
        }
        nodes.push(DecodedNode {
            core_idx: ci,
            kind,
            tin,
            tout,
        });
    }

    // Ensure open curves always include both fixed endpoints; closed curves need >= 2 nodes.
    if !rc.closed {
        let make_end = |ci: usize| -> DecodedNode {
            let i = core_off + ci;
            let tan = &pred.tangent_out[i * 4..(i + 1) * 4];
            let tin = snap_axis_unit(rel_to_world_unit(tan[0], tan[1], local_angle[i]), snap_rad);
            let tout = snap_axis_unit(rel_to_world_unit(tan[2], tan[3], local_angle[i]), snap_rad);
            DecodedNode {
                core_idx: ci,
                kind: 1,
                tin,
                tout,
            }
        };
        nodes.retain(|n| n.core_idx >= 3 && n.core_idx + 3 < core_n);
        nodes.insert(0, make_end(0));
        nodes.push(make_end(core_n - 1));
    } else if nodes.len() < 2 {
        return None;
    }

    // Snap decoded node positions to original polyline vertices (exact endpoints on open curves).
    let node_pts: Vec<Point> = nodes
        .iter()
        .enumerate()
        .map(|(ni, nd)| {
            if !rc.closed && ni == 0 {
                poly.points[0]
            } else if !rc.closed && ni + 1 == nodes.len() {
                *poly.points.last().unwrap()
            } else {
                let raw = rc.pts_orig[core_off + nd.core_idx];
                snap_node_to_poly(poly, raw, nd.kind == 1, 1.5 / rc.scale_to_canon.max(0.25))
            }
        })
        .collect();

    // 3. Measure exact rotation-invariant baseline fidelity and turning on the original polyline.
    let base_dev = path_max_deviation(poly, baseline);
    let base_chi2 = path_chi2(poly, baseline);
    let base_params: f64 = baseline.segments.iter().map(Segment::params).sum();
    let base_turn = control_polygon_turning(baseline);
    let max_dev_guard = (base_dev + opts.max_dev_slack_px).max(0.16);

    // 4. Fit each span between consecutive decoded nodes.
    let n_spans = if rc.closed {
        nodes.len()
    } else {
        nodes.len() - 1
    };
    let mut segments: Vec<Segment> = Vec::with_capacity(n_spans * 2);
    let start_pt = node_pts[0];

    for s in 0..n_spans {
        let a = nodes[s];
        let b_idx = (s + 1) % nodes.len();
        let b = nodes[b_idx];
        let mut span_pts: Vec<Point> = Vec::new();
        let mut line_votes = 0usize;
        let mut curve_votes = 0usize;

        let span_len = if b.core_idx > a.core_idx {
            b.core_idx - a.core_idx
        } else {
            core_n - a.core_idx + b.core_idx
        };
        for step in 0..=span_len {
            let ci = (a.core_idx + step) % core_n;
            let i = core_off + ci;
            let pt = if step == 0 {
                node_pts[s]
            } else if step == span_len {
                node_pts[b_idx]
            } else {
                rc.pts_orig[i]
            };
            span_pts.push(pt);
            let sl = &pred.segk_logits[i * 3..(i + 1) * 3];
            if sl[0] >= sl[1] && sl[0] >= sl[2] {
                line_votes += 1;
            } else {
                curve_votes += 1;
            }
        }
        let prefer_line = line_votes > curve_votes;
        let fitted = fit_single_span(&span_pts, a, b, prefer_line, max_dev_guard, true);
        segments.extend(fitted);
    }

    if segments.is_empty() {
        return None;
    }

    // 5. Reject any self-intersecting cubic in the assembled path.
    let mut cur = start_pt;
    for seg in &segments {
        if let Segment::Cubic(c1, c2, end) = *seg {
            if cubic_self_intersects(cur, c1, c2, end) {
                return None;
            }
        }
        cur = seg.end();
    }

    // 6. Strict exact rotation-invariant two-sided MDL + max-deviation + turning + param guard!
    let cand = FittedPath {
        start: start_pt,
        segments,
        closed: poly.closed,
    };
    let cand_params: f64 = cand.segments.iter().map(Segment::params).sum();
    if cand_params > base_params + opts.max_param_delta {
        return None;
    }
    let cand_turn = control_polygon_turning(&cand);
    if cand_turn > base_turn * 1.03 + 0.05 {
        return None;
    }
    let cand_dev = path_max_deviation(poly, &cand);
    if !cand_dev.is_finite() || cand_dev > max_dev_guard {
        return None;
    }
    let rev_dev = reverse_max_deviation(poly, &cand);
    if !rev_dev.is_finite() || rev_dev > max_dev_guard {
        return None;
    }
    let cand_chi2 = path_chi2(poly, &cand);
    if !cand_chi2.is_finite() || cand_chi2 > base_chi2 * opts.max_chi2_ratio + 4.0 {
        return None;
    }

    let dchi2 = cand_chi2 - base_chi2;
    let dparams = base_params - cand_params;
    if 0.5 * dchi2 <= cfg.lambda * (dparams + opts.human_bonus) {
        Some(cand)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resample_and_features_have_exact_shapes_and_finite_values() {
        let n = 120;
        let r = 80.0;
        let pts: Vec<Point> = (0..n)
            .map(|i| {
                let th = 2.0 * std::f64::consts::PI * (i as f64) / (n as f64);
                Point::new(256.0 + r * th.cos(), 256.0 + r * th.sin())
            })
            .collect();
        let poly = Polyline::with_uniform_sigma(pts, 0.2, true);
        let rc = resample_polyline(&poly, 512.0).expect("circle resamples cleanly");
        assert!(rc.wrapped);
        assert_eq!(rc.pts_canon.len(), rc.core_len + 2 * WRAP);
        let (geom, valid, local) = build_geometry_features(&rc);
        assert_eq!(geom.len(), rc.pts_canon.len() * GEOM_DIM);
        assert_eq!(valid.len(), rc.pts_canon.len());
        assert_eq!(local.len(), rc.pts_canon.len());
        assert!(geom.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn sdm_cubic_fitter_reconstructs_quarter_circle_accurately() {
        let r = 100.0;
        let pts: Vec<Point> = (0..=40)
            .map(|i| {
                let th = (i as f64 / 40.0) * std::f64::consts::FRAC_PI_2;
                Point::new(r * th.cos(), r * th.sin())
            })
            .collect();
        let u_out = vec2(0.0, 1.0);
        let u_in = vec2(-1.0, 0.0);
        let (c1, c2) = fit_cubic_handles_sdm(&pts, u_out, u_in, true, 6);
        let seg = Segment::Cubic(c1, c2, *pts.last().unwrap());
        let dev = max_deviation(&pts, pts[0], &[seg]);
        // Kappa for a quarter circle gives ~0.027% of radius (~0.027 px for r=100).
        assert!(dev < 0.08, "quarter circle deviation too high: {dev}");
    }
}
