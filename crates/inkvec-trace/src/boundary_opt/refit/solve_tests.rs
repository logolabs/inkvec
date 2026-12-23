//! The pixels' Jacobian against difference quotients of the exactly rendered error, over
//! every kind of curve, join and primitive at once.

use super::super::params::tests::zoo;
use super::super::{band, build_vars, chain_map, parts, Problem};
use super::*;
use crate::gradient::FillModel;

#[test]
fn the_pixels_gradient_is_the_difference_quotient() {
    let (map, fitted, prims) = zoo();
    let params = Params::new(&map, &fitted, &prims);
    let chains = chain_map(&map, &params, &fitted, &prims);
    let vars = build_vars(&chains);
    // An image with nothing to do with the drawing, so that no residual is near zero.
    let rgb: Vec<[f32; 3]> = (0..map.width * map.height)
        .map(|i| [0.1, 0.5, 0.9].map(|c| c + 0.08 * ((i * 31 % 17) as f32 / 17.0)))
        .collect();
    let fills = [
        FillModel::Flat([0.9, 0.8, 0.95]),
        FillModel::Flat([0.2, 0.4, 0.1]),
    ];
    let mut prob = Problem::new(&chains, &vars, &rgb, &fills, None);
    assert!(band::setup(&mut prob));
    let mut work = Work::new(&vars, params.start.len());
    // Off the start, where two sides of a rectangle lie on pixel boundaries: moving one up
    // changes one row and moving it down another, so the error has a kink there.
    let mut x: Vec<f64> = params
        .start
        .iter()
        .enumerate()
        .map(|(i, v)| v + 0.05 * ((i * 37 % 11) as f64 / 11.0 - 0.47) / params.scale[i].max(1.0))
        .collect();
    let parts = parts(&prob, &params);
    assert_eq!(
        parts.iter().map(|p| p.active.edges.len()).sum::<usize>(),
        fitted.len()
    );
    for part in &parts {
        prob.active = Some(part.active.clone());
        for (l, &i) in part.unknowns.iter().enumerate() {
            work.local[i as usize] = l as u32;
        }
        let rows = linearise(&mut prob, &params, part, &x, &mut work);
        let mut grad = vec![0.0; part.unknowns.len()];
        let mut from = 0;
        for (&to, r) in rows.ends.iter().zip(&rows.res) {
            for (i, v) in rows.idx[from..to].iter().zip(&rows.val[from..to]) {
                grad[*i as usize] += (0..4).map(|c| v[c] * r[c]).sum::<f64>();
            }
            from = to;
        }
        for (&i, g) in part.unknowns.iter().zip(&grad) {
            let (i, h) = (i as usize, 1e-5);
            let keep = x[i];
            x[i] = keep + h;
            let up = objective(&mut prob, &params, part, &x, 0.0, &mut work);
            x[i] = keep - h;
            let down = objective(&mut prob, &params, part, &x, 0.0, &mut work);
            x[i] = keep;
            let quotient = (up - down) / (2.0 * h);
            assert!(
                (g - quotient).abs() < 1e-4 * (1.0 + g.abs()),
                "unknown {i}: {g} against {quotient}"
            );
        }
    }
}
