use super::solve::Seen;
use super::*;
use crate::gradient::{FillModel, Interp};

const SIZE: (usize, usize) = (72, 60);

fn glaze(c: (f64, f64), r: f64, aspect: f64, color: [f32; 3], highlight: bool) -> Glaze {
    Glaze {
        c,
        r,
        aspect,
        angle: 0.4,
        color,
        from: 0.3,
        highlight,
    }
}

/// `fill` over the whole page, as a renderer would leave it.
fn drawn(fill: &FillModel) -> Vec<[f32; 3]> {
    let eval = fill.eval();
    (0..SIZE.0 * SIZE.1)
        .map(|p| {
            let c = eval.color_at((p % SIZE.0) as f64, (p / SIZE.0) as f64);
            c.map(|v| (v * 255.0).round() / 255.0)
        })
        .collect()
}

/// All of `rgb`, where a ramp narrower than `least_ramp` px may not be drawn.
fn seen<'a>(rgb: &'a [[f32; 3]], px: &'a [usize], least_ramp: f64) -> Seen<'a> {
    Seen {
        rgb,
        size: SIZE,
        px,
        rim: &[],
        rim_weight: 0.0,
        least_ramp,
        thorough: super::THOROUGH,
    }
}

/// Half the squared error of `f` in levels, and 8 per number.
fn cost(f: &FillModel, rgb: &[[f32; 3]]) -> f64 {
    let own = drawn(f);
    let off = own
        .iter()
        .zip(rgb)
        .flat_map(|(a, b)| (0..3).map(move |k| a[k] - b[k]));
    let sum: f64 = off.map(|d| f64::from(d * 255.0).powi(2)).sum();
    0.5 * sum + 8.0 * f.params()
}

/// Two highlights that run into each other over one colour: the picture no set of regions with
/// one gradient each can draw. It comes back as it was drawn.
#[test]
fn overlapping_layers_are_told_apart() {
    let glazes = vec![
        glaze((26.0, 24.0), 20.0, 1.5, [0.95, 0.7, 0.5], true),
        glaze((44.0, 32.0), 18.0, 1.0, [0.9, 0.8, 0.3], true),
    ];
    let base = Box::new(FillModel::Flat([0.8, 0.3, 0.2]));
    let rgb = drawn(&FillModel::Glazed { base, glazes });
    let px: Vec<usize> = (0..rgb.len()).collect();
    let starts = [FillModel::Flat(rgb[0]), FillModel::Flat([0.5; 3])];
    let layer = 8.0 * Glaze::LEAST_PARAMS;
    let own = |f: &FillModel| cost(f, &rgb);
    let fill = solve(&seen(&rgb, &px, 0.0), &starts, &[], own, layer, || false);
    let worst = drawn(&fill)
        .iter()
        .zip(&rgb)
        .flat_map(|(a, b)| (0..3).map(move |k| (a[k] - b[k]).abs()))
        .fold(0.0, f32::max);
    assert!(worst < 2.5 / 255.0, "{} levels off", worst * 255.0);
    assert_eq!(fill.glazes().len(), 2);
}

/// What one fill explains gets no layers: a layer has to pay for its numbers.
#[test]
fn a_plain_ramp_gets_no_layers() {
    let ramp = FillModel::Linear {
        p0: (0.0, 0.0),
        p1: (71.0, 0.0),
        c0: [0.2, 0.3, 0.4],
        c1: [0.8, 0.6, 0.5],
        interp: Interp::Srgb,
        mids: Vec::new(),
    };
    let rgb = drawn(&ramp);
    let px: Vec<usize> = (0..rgb.len()).collect();
    let seen = seen(&rgb, &px, 0.0);
    let cost = |f: &FillModel| 8.0 * f.params() + if drawn(f) == rgb { 0.0 } else { 50.0 };
    let layer = 8.0 * Glaze::LEAST_PARAMS;
    let fill = solve(&seen, std::slice::from_ref(&ramp), &[], cost, layer, || {
        false
    });
    assert!(fill.glazes().is_empty());
}

/// One part that may not be drawn does not end the search. In turn: a stop the base has in
/// excess, which drifts to its centre and takes a colour of its own (the search on
/// `noto-emoji/emoji_u1f351` ended there without a layer, and it came back in 19 pieces); a
/// highlight whose ramp is narrower than one may be; and a needle of a layer.
#[test]
fn a_part_that_may_not_be_drawn_does_not_end_the_search() {
    // The body's centre, radius, aspect, colours and the end of its flat core; the highlight's
    // centre, radius and aspect.
    type Body = ((f64, f64), f64, f64, [[f32; 3]; 2], f64);
    let cases: [(Body, ((f64, f64), f64, f64)); 3] = [
        (
            (
                (37.0, 27.0),
                30.0,
                1.4,
                [[0.8, 0.5, 0.3], [0.9, 0.3, 0.0]],
                0.6,
            ),
            ((36.0, 30.0), 20.0, 1.7),
        ),
        (
            (
                (37.0, 33.0),
                59.0,
                1.4,
                [[0.8, 0.7, 0.2], [0.8, 0.4, 0.2]],
                0.4,
            ),
            ((41.0, 43.0), 9.0, 2.1),
        ),
        (
            (
                (41.0, 18.0),
                38.0,
                1.1,
                [[0.9, 0.6, 0.2], [0.9, 0.2, 0.2]],
                0.6,
            ),
            ((37.0, 16.0), 19.0, 2.0),
        ),
    ];
    let edge = (3.0, 3.0);
    for ((c, r, aspect, [c0, c1], core), light) in cases {
        let body = |mids: Vec<(f64, [f32; 3])>| FillModel::Radial {
            c,
            r,
            c0,
            c1,
            interp: Interp::Srgb,
            aspect,
            angle: 0.4,
            mids,
        };
        let picture = FillModel::Glazed {
            base: Box::new(body(vec![(core, c0)])),
            glazes: vec![glaze(light.0, light.1, light.2, [1.0, 0.8, 0.6], true)],
        };
        let rgb = drawn(&picture);
        // The body with a stop at every third, as the fitter leaves one.
        let at = |t: f64| {
            let on = ((t - core) / (1.0 - core)).max(0.0) as f32;
            (t, std::array::from_fn(|k| c0[k] + (c1[k] - c0[k]) * on))
        };
        let start = body(vec![at(0.33), at(0.67)]);
        let px: Vec<usize> = (0..rgb.len()).collect();
        let allowed = |f: &FillModel| {
            if f.has_edge(edge) {
                f64::INFINITY
            } else {
                cost(f, &rgb)
            }
        };
        let seen = seen(&rgb, &px, edge.1 * 1.000_001);
        let layer = 8.0 * Glaze::LEAST_PARAMS;
        let fill = solve(&seen, &[start], &[], allowed, layer, || false);
        // They cost 220 to 530, and 16,000 to 260,000 where the search ends early.
        assert!(allowed(&fill) < 1000.0, "{}: {fill:?}", allowed(&fill));
    }
}

/// The file says what the model does: solid to `from`, clear at the rim, or the reverse.
#[test]
fn a_layer_is_written_as_it_is_evaluated() {
    let mut g = glaze((10.0, 12.0), 8.0, 2.0, [1.0, 0.5, 0.0], true);
    let along = |g: &Glaze, t: f64| {
        let (s, c) = g.sin_cos();
        g.opacity_at(g.c.0 + t * g.r * c, g.c.1 + t * g.r * s, (s, c))
    };
    assert_eq!((along(&g, 0.2), along(&g, 1.1)), (1.0, 0.0));
    assert!((along(&g, 0.65) - 0.5).abs() < 1e-9);
    let svg = g.to_svg("a");
    let stops = "<stop offset=\"0.300\" stop-color=\"#ff8000\"/>\
                 <stop offset=\"1.000\" stop-color=\"#ff8000\" stop-opacity=\"0\"/>";
    assert!(svg.contains(stops), "{svg}");
    g.highlight = false;
    assert_eq!((along(&g, 0.2), along(&g, 1.1)), (0.0, 1.0));
    assert!(g
        .to_svg("a")
        .contains("offset=\"0.300\" stop-color=\"#ff8000\" stop-opacity=\"0\""));
}
