//! A fill model's own arithmetic: where a gradient evaluates to what, what it costs, and
//! the SVG it is written as.
//!
//! `tests/gradient.rs` fits models to synthetic images and checks the selection. These
//! tests take the fitted model as given and pin what everything downstream reads from it:
//!
//! * `FillModel::color_at` is SVG's gradient: the projection onto the axis (linear) or the
//!   normalised elliptical radius (radial), padded beyond the ends, piecewise linear
//!   between stops, in the model's interpolation space;
//! * `FillModel::params` is the documented parameter count per family plus four per
//!   interior stop, and `kind` names every family;
//! * `fill_to_svg` and `fade_to_svg` write the exact fragment the emitter embeds, digits
//!   included (three decimals for coordinates, offsets and opacities, four for the squash).

use std::f64::consts::FRAC_PI_2;

use inkvec_trace::color::to_hex;
use inkvec_trace::gradient::{
    bic_lambda, fade_to_svg, fill_to_svg, FillModel, Interp, PARAMS_FLAT, PARAMS_LINEAR,
    PARAMS_RADIAL, PARAMS_RADIAL_ELLIPTIC, PARAMS_STOP,
};

const BLACK: [f32; 3] = [0.0, 0.0, 0.0];
const WHITE: [f32; 3] = [1.0, 1.0, 1.0];
const RED: [f32; 3] = [1.0, 0.0, 0.0];

fn linear(interp: Interp, mids: Vec<(f64, [f32; 3])>) -> FillModel {
    FillModel::Linear {
        p0: (0.0, 0.0),
        p1: (10.0, 0.0),
        c0: BLACK,
        c1: WHITE,
        interp,
        mids,
    }
}

fn radial(aspect: f64, angle: f64) -> FillModel {
    FillModel::Radial {
        c: (5.0, 6.0),
        r: 4.0,
        c0: BLACK,
        c1: WHITE,
        interp: Interp::Srgb,
        aspect,
        angle,
        mids: Vec::new(),
    }
}

fn near(a: [f32; 3], b: [f32; 3], tol: f32) -> bool {
    a.iter().zip(&b).all(|(x, y)| (x - y).abs() <= tol)
}

fn assert_rgb(got: [f32; 3], want: [f32; 3], tol: f32) {
    assert!(near(got, want, tol), "expected {want:?}, got {got:?}");
}

// ------------------------------------------------------------------ evaluation

#[test]
fn a_flat_fill_is_the_same_everywhere() {
    let f = FillModel::Flat([0.2, 0.4, 0.6]);
    for (x, y) in [(0.0, 0.0), (-50.0, 3.0), (1e6, -1e6)] {
        assert_eq!(f.color_at(x, y), [0.2, 0.4, 0.6]);
    }
    assert_eq!(f.representative(), [0.2, 0.4, 0.6]);
    assert!(!f.is_gradient());
}

#[test]
fn a_linear_gradient_projects_onto_its_axis_and_pads() {
    let g = linear(Interp::Srgb, Vec::new());
    assert_eq!(g.color_at(0.0, 0.0), BLACK);
    assert_eq!(g.color_at(10.0, 0.0), WHITE);
    // Off the axis only the projection counts.
    assert_rgb(g.color_at(5.0, 37.0), [0.5; 3], 1e-6);
    assert_rgb(g.color_at(2.5, -4.0), [0.25; 3], 1e-6);
    // Pad spread beyond either end.
    assert_eq!(g.color_at(-3.0, 1.0), BLACK);
    assert_eq!(g.color_at(25.0, 1.0), WHITE);
    assert!(g.is_gradient());
}

#[test]
fn a_degenerate_axis_paints_the_first_stop() {
    let g = FillModel::Linear {
        p0: (3.0, 3.0),
        p1: (3.0, 3.0),
        c0: RED,
        c1: WHITE,
        interp: Interp::Srgb,
        mids: Vec::new(),
    };
    for (x, y) in [(3.0, 3.0), (10.0, -2.0)] {
        assert_eq!(g.color_at(x, y), RED);
    }
}

#[test]
fn interior_stops_make_the_profile_piecewise_linear() {
    let g = linear(Interp::Srgb, vec![(0.5, RED)]);
    assert_eq!(g.color_at(5.0, 0.0), RED);
    assert_rgb(g.color_at(2.5, 0.0), [0.5, 0.0, 0.0], 1e-6);
    assert_rgb(g.color_at(7.5, 0.0), [1.0, 0.5, 0.5], 1e-6);
    // Two stops at one offset are a hard edge: the lower stop below, the upper above.
    let edge = linear(Interp::Srgb, vec![(0.5, RED), (0.5, [0.0, 0.0, 1.0])]);
    assert_rgb(edge.color_at(4.9, 0.0), [0.98, 0.0, 0.0], 1e-5);
    assert_rgb(edge.color_at(5.1, 0.0), [0.02, 0.02, 1.0], 1e-5);
}

#[test]
fn linear_light_interpolation_brightens_the_midpoint() {
    let g = linear(Interp::LinearRgb, Vec::new());
    // The ends survive the round trip through linear light.
    assert_rgb(g.color_at(0.0, 0.0), BLACK, 1e-6);
    assert_rgb(g.color_at(10.0, 0.0), WHITE, 1e-6);
    // Half way in linear light is 0.5 linear, which is sRGB 0.7354.
    assert_rgb(g.color_at(5.0, 0.0), [0.735_357; 3], 1e-4);
}

#[test]
fn a_circular_radial_gradient_measures_distance_over_radius() {
    let g = radial(1.0, 0.0);
    assert_eq!(g.color_at(5.0, 6.0), BLACK);
    assert_rgb(g.color_at(7.0, 6.0), [0.5; 3], 1e-6);
    assert_rgb(g.color_at(5.0, 4.0), [0.5; 3], 1e-6);
    // 3-4-5 triangle: distance 2.5 of a radius 4 is t = 0.625 ... at (5 + 1.5, 6 + 2).
    assert_rgb(g.color_at(6.5, 8.0), [0.625; 3], 1e-6);
    assert_eq!(g.color_at(50.0, 6.0), WHITE);
    // The angle is ignored for a circle.
    assert_eq!(radial(1.0, 1.234).color_at(6.5, 8.0), g.color_at(6.5, 8.0));
}

#[test]
fn an_elliptical_radial_gradient_squashes_across_its_angle() {
    // Semi-axis 4 along x, 2 across it.
    let g = radial(2.0, 0.0);
    assert_rgb(g.color_at(9.0, 6.0), WHITE, 1e-6);
    assert_rgb(g.color_at(5.0, 8.0), WHITE, 1e-6);
    assert_rgb(g.color_at(5.0, 7.0), [0.5; 3], 1e-6);
    assert_rgb(g.color_at(7.0, 6.0), [0.5; 3], 1e-6);
    // A quarter turn swaps the axes.
    let t = radial(2.0, FRAC_PI_2);
    assert_rgb(t.color_at(5.0, 10.0), WHITE, 1e-6);
    assert_rgb(t.color_at(6.0, 6.0), [0.5; 3], 1e-6);
    assert_rgb(t.color_at(5.0, 8.0), [0.5; 3], 1e-6);
}

#[test]
fn a_radial_gradient_without_a_radius_paints_its_centre_colour() {
    let g = FillModel::Radial {
        c: (0.0, 0.0),
        r: 0.0,
        c0: RED,
        c1: WHITE,
        interp: Interp::Srgb,
        aspect: 3.0,
        angle: 0.4,
        mids: Vec::new(),
    };
    assert_eq!(g.color_at(10.0, 10.0), RED);
}

#[test]
fn the_representative_colour_is_the_midpoint_of_the_end_stops() {
    assert_rgb(
        linear(Interp::Srgb, vec![(0.3, RED)]).representative(),
        [0.5; 3],
        0.0,
    );
    let r = FillModel::Radial {
        c: (0.0, 0.0),
        r: 1.0,
        c0: RED,
        c1: [0.0, 0.0, 1.0],
        interp: Interp::LinearRgb,
        aspect: 1.0,
        angle: 0.0,
        mids: Vec::new(),
    };
    assert_rgb(r.representative(), [0.5, 0.0, 0.5], 0.0);
}

// ------------------------------------------------------------------ description length

#[test]
fn params_count_the_family_and_its_interior_stops() {
    assert_eq!(FillModel::Flat(RED).params(), PARAMS_FLAT);
    assert_eq!(linear(Interp::Srgb, Vec::new()).params(), PARAMS_LINEAR);
    let two = vec![(0.3, RED), (0.6, WHITE)];
    assert_eq!(
        linear(Interp::Srgb, two.clone()).params(),
        PARAMS_LINEAR + 2.0 * PARAMS_STOP
    );
    assert_eq!(radial(1.0, 0.0).params(), PARAMS_RADIAL);
    assert_eq!(radial(1.5, 0.0).params(), PARAMS_RADIAL_ELLIPTIC);
    let mut e = radial(1.5, 0.0);
    if let FillModel::Radial { mids, .. } = &mut e {
        *mids = two;
    }
    assert_eq!(e.params(), PARAMS_RADIAL_ELLIPTIC + 2.0 * PARAMS_STOP);
    // The documented numbers.
    assert_eq!(
        (
            PARAMS_FLAT,
            PARAMS_LINEAR,
            PARAMS_RADIAL,
            PARAMS_RADIAL_ELLIPTIC,
            PARAMS_STOP
        ),
        (3.0, 10.0, 9.0, 11.0, 4.0)
    );
}

#[test]
fn every_family_has_its_own_name() {
    let with_interp = |m: FillModel, i: Interp| match m {
        FillModel::Radial {
            c,
            r,
            c0,
            c1,
            aspect,
            angle,
            mids,
            ..
        } => FillModel::Radial {
            c,
            r,
            c0,
            c1,
            interp: i,
            aspect,
            angle,
            mids,
        },
        other => other,
    };
    let names = [
        FillModel::Flat(RED).kind(),
        linear(Interp::Srgb, Vec::new()).kind(),
        linear(Interp::LinearRgb, Vec::new()).kind(),
        radial(1.0, 0.0).kind(),
        radial(2.0, 0.0).kind(),
        with_interp(radial(1.0, 0.0), Interp::LinearRgb).kind(),
        with_interp(radial(2.0, 0.0), Interp::LinearRgb).kind(),
    ];
    assert_eq!(
        names,
        [
            "flat",
            "linear/srgb",
            "linear/lin",
            "radial/srgb",
            "ellipse/srgb",
            "radial/lin",
            "ellipse/lin"
        ]
    );
}

#[test]
fn the_bic_lambda_is_half_the_log_of_the_sample_count() {
    assert!((bic_lambda(100) - 0.5 * 100f64.ln()).abs() < 1e-15);
    assert!((bic_lambda(2) - 0.5 * 2f64.ln()).abs() < 1e-15);
    // Fewer than two observations are counted as two.
    assert_eq!(bic_lambda(0), bic_lambda(2));
    assert_eq!(bic_lambda(1), bic_lambda(2));
    assert!(bic_lambda(1000) > bic_lambda(999));
}

// ------------------------------------------------------------------ SVG

#[test]
fn hex_colours_round_and_clamp_each_channel() {
    assert_eq!(to_hex(BLACK), "#000000");
    assert_eq!(to_hex(WHITE), "#ffffff");
    // 0.5 * 255 = 127.5 rounds away from zero.
    assert_eq!(to_hex([0.5, 0.2, 0.8]), "#8033cc");
    assert_eq!(to_hex([-1.0, 2.0, 0.0]), "#00ff00");
}

#[test]
fn a_flat_fill_needs_no_defs() {
    assert_eq!(
        fill_to_svg(&FillModel::Flat(RED), "g0"),
        (String::new(), "#ff0000".to_string())
    );
}

#[test]
fn a_linear_gradient_is_written_digit_for_digit() {
    let g = FillModel::Linear {
        p0: (0.0, 0.25),
        p1: (10.5, -2.125),
        c0: BLACK,
        c1: WHITE,
        interp: Interp::Srgb,
        mids: vec![(0.25, RED)],
    };
    let (defs, fill) = fill_to_svg(&g, "g1");
    assert_eq!(fill, "url(#g1)");
    assert_eq!(
        defs,
        "<linearGradient id=\"g1\" gradientUnits=\"userSpaceOnUse\" x1=\"0.000\" \
         y1=\"0.250\" x2=\"10.500\" y2=\"-2.125\"><stop offset=\"0\" \
         stop-color=\"#000000\"/><stop offset=\"0.250\" stop-color=\"#ff0000\"/><stop \
         offset=\"1\" stop-color=\"#ffffff\"/></linearGradient>"
    );
    let (lin, _) = fill_to_svg(&linear(Interp::LinearRgb, Vec::new()), "g2");
    assert!(
        lin.starts_with(
            "<linearGradient id=\"g2\" gradientUnits=\"userSpaceOnUse\" \
             color-interpolation=\"linearRGB\" x1=\"0.000\""
        ),
        "{lin}"
    );
}

#[test]
fn a_circular_radial_gradient_has_no_transform() {
    let (defs, fill) = fill_to_svg(&radial(1.0, 0.7), "r");
    assert_eq!(fill, "url(#r)");
    assert_eq!(
        defs,
        "<radialGradient id=\"r\" gradientUnits=\"userSpaceOnUse\" cx=\"5.000\" \
         cy=\"6.000\" r=\"4.000\"><stop offset=\"0\" stop-color=\"#000000\"/><stop \
         offset=\"1\" stop-color=\"#ffffff\"/></radialGradient>"
    );
}

#[test]
fn an_elliptical_radial_gradient_carries_its_squash_and_rotation() {
    let (defs, _) = fill_to_svg(&radial(2.0, FRAC_PI_2), "e");
    assert!(
        defs.starts_with(
            "<radialGradient id=\"e\" gradientUnits=\"userSpaceOnUse\" \
             gradientTransform=\"translate(5.000 6.000) rotate(90.00) scale(1 0.5000) \
             translate(-5.000 -6.000)\" cx=\"5.000\" cy=\"6.000\" r=\"4.000\">"
        ),
        "{defs}"
    );
}

#[test]
fn a_flat_fade_is_a_plain_colour() {
    let (defs, fill) = fade_to_svg(&FillModel::Flat([0.4; 3]), &FillModel::Flat(RED), "f");
    assert_eq!((defs.as_str(), fill.as_str()), ("", "#ff0000"));
}

#[test]
fn a_fade_writes_each_stop_with_its_colour_and_opacity() {
    // Opacity 1 -> 0.25 -> 0 over the alpha profile's geometry; the colour is flat red.
    let alpha = FillModel::Linear {
        p0: (0.0, 0.0),
        p1: (8.0, 0.0),
        c0: WHITE,
        c1: BLACK,
        interp: Interp::Srgb,
        mids: vec![(0.5, [0.25; 3])],
    };
    let (defs, fill) = fade_to_svg(&alpha, &FillModel::Flat(RED), "a");
    assert_eq!(fill, "url(#a)");
    assert_eq!(
        defs,
        "<linearGradient id=\"a\" gradientUnits=\"userSpaceOnUse\" x1=\"0.000\" \
         y1=\"0.000\" x2=\"8.000\" y2=\"0.000\"><stop offset=\"0\" stop-color=\"#ff0000\" \
         stop-opacity=\"1.000\"/><stop offset=\"0.500\" stop-color=\"#ff0000\" \
         stop-opacity=\"0.250\"/><stop offset=\"1\" stop-color=\"#ff0000\" \
         stop-opacity=\"0.000\"/></linearGradient>"
    );
    // A colour profile with its own stops colours each stop in turn.
    let colour = FillModel::Linear {
        p0: (0.0, 0.0),
        p1: (8.0, 0.0),
        c0: RED,
        c1: [0.0, 0.0, 1.0],
        interp: Interp::Srgb,
        mids: vec![(0.5, [0.0, 1.0, 0.0])],
    };
    let (defs, _) = fade_to_svg(&alpha, &colour, "b");
    let colours: Vec<&str> = defs
        .match_indices("stop-color=\"")
        .map(|(i, m)| &defs[i + m.len()..i + m.len() + 7])
        .collect();
    assert_eq!(colours, ["#ff0000", "#00ff00", "#0000ff"]);
    assert_eq!(defs.matches("stop-opacity=").count(), 3);
}
