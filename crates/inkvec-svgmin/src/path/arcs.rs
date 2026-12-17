// Copyright 2018 the Kurbo Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Arc conversion adapted from Kurbo 0.13.1 (src/svg.rs and src/arc.rs).

use core::f64::consts::{FRAC_PI_2, PI};
use inkvec_core::math::DetMath;
use kurbo::{Arc, Point, SvgArc, Vec2};

pub(super) fn from_svg_arc(arc: &SvgArc) -> Option<Arc> {
    // Have to check this first, otherwise `sum_of_sq` will be 0.
    if arc.is_straight_line() {
        return None;
    }

    let mut rx = arc.radii.x.abs();
    let mut ry = arc.radii.y.abs();

    let xr = arc.x_rotation % (2.0 * PI);
    let (sin_phi, cos_phi) = xr.det_sin_cos();
    let hd_x = (arc.from.x - arc.to.x) * 0.5;
    let hd_y = (arc.from.y - arc.to.y) * 0.5;
    let hs_x = (arc.from.x + arc.to.x) * 0.5;
    let hs_y = (arc.from.y + arc.to.y) * 0.5;

    // F6.5.1
    let p = Vec2::new(
        cos_phi * hd_x + sin_phi * hd_y,
        -sin_phi * hd_x + cos_phi * hd_y,
    );

    // Sanitize the radii.
    // If rf > 1 it means the radii are too small for the arc to
    // possibly connect the end points. In this situation we scale
    // them up according to the formula provided by the SVG spec.

    // F6.6.2
    let rf = p.x * p.x / (rx * rx) + p.y * p.y / (ry * ry);
    if rf > 1.0 {
        let scale = rf.sqrt();
        rx *= scale;
        ry *= scale;
    }

    let rxry = rx * ry;
    let rxpy = rx * p.y;
    let rypx = ry * p.x;
    let sum_of_sq = rxpy * rxpy + rypx * rypx;

    if sum_of_sq == 0.0 || !sum_of_sq.is_finite() {
        return None;
    }

    // F6.5.2
    let sign_coe = if arc.large_arc == arc.sweep {
        -1.0
    } else {
        1.0
    };
    let coe = sign_coe * ((rxry * rxry - sum_of_sq) / sum_of_sq).abs().sqrt();
    let transformed_cx = coe * rxpy / ry;
    let transformed_cy = -coe * rypx / rx;

    // F6.5.3
    let center = Point::new(
        cos_phi * transformed_cx - sin_phi * transformed_cy + hs_x,
        sin_phi * transformed_cx + cos_phi * transformed_cy + hs_y,
    );

    let start_v = Vec2::new((p.x - transformed_cx) / rx, (p.y - transformed_cy) / ry);
    let end_v = Vec2::new((-p.x - transformed_cx) / rx, (-p.y - transformed_cy) / ry);

    let start_angle = start_v.y.det_atan2(start_v.x);

    let mut sweep_angle = (end_v.y.det_atan2(end_v.x) - start_angle) % (2.0 * PI);

    if arc.sweep && sweep_angle < 0.0 {
        sweep_angle += 2.0 * PI;
    } else if !arc.sweep && sweep_angle > 0.0 {
        sweep_angle -= 2.0 * PI;
    }

    Some(Arc {
        center,
        radii: Vec2::new(rx, ry),
        start_angle,
        sweep_angle,
        x_rotation: arc.x_rotation,
    })
}

pub(super) fn for_each_cubic(arc: Arc, mut emit: impl FnMut(Point, Point, Point)) {
    let scaled_err = arc.radii.x.max(arc.radii.y) / 0.1;
    let n_err = (1.1163 * scaled_err).det_powf(1.0 / 6.0).max(3.999_999);
    let n = (n_err * arc.sweep_angle.abs() * (1.0 / (2.0 * PI))).ceil();
    let step = arc.sweep_angle / n;
    let arm = (4.0 / 3.0) * (0.25 * step).abs().det_tan() * arc.sweep_angle.signum();
    let sample = |angle| sample_ellipse(arc.radii, arc.x_rotation, angle);
    let mut angle0 = arc.start_angle;
    let mut p0 = sample(angle0);
    for _ in 0..n as usize {
        let angle1 = angle0 + step;
        let p1 = p0 + arm * sample(angle0 + FRAC_PI_2);
        let p3 = sample(angle1);
        let p2 = p3 - arm * sample(angle1 + FRAC_PI_2);
        emit(arc.center + p1, arc.center + p2, arc.center + p3);
        angle0 = angle1;
        p0 = p3;
    }
}

fn sample_ellipse(radii: Vec2, x_rotation: f64, angle: f64) -> Vec2 {
    let (angle_sin, angle_cos) = angle.det_sin_cos();
    let u = radii.x * angle_cos;
    let v = radii.y * angle_sin;
    rotate_pt(Vec2::new(u, v), x_rotation)
}

/// Rotate `pt` about the origin by `angle` radians.
fn rotate_pt(pt: Vec2, angle: f64) -> Vec2 {
    let (angle_sin, angle_cos) = angle.det_sin_cos();
    Vec2::new(
        pt.x * angle_cos - pt.y * angle_sin,
        pt.x * angle_sin + pt.y * angle_cos,
    )
}
