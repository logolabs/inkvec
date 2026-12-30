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
        let mut rows = Rows::default();
        linearise(&mut prob, &params, part, &x, &mut work, &mut rows);
        let mut grad = vec![0.0; part.unknowns.len()];
        for (s, val, r) in rows.pixels() {
            let set = rows.set(s);
            for (a, &i) in set.iter().enumerate() {
                grad[i as usize] += (0..4).map(|c| val[c * set.len() + a] * r[c]).sum::<f64>();
            }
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

/// The normal equations are the sums over the pixels and the prices that they stand for,
/// whichever pixels share a set of unknowns and wherever the ordering puts those.
#[test]
fn the_normal_equations_are_the_sums() {
    let n = 7u32;
    let mut rows = Rows::default();
    rows.reset(n as usize);
    let mut plain = (
        vec![vec![0.0; n as usize]; n as usize],
        vec![0.0; n as usize],
    );
    let order: Vec<u32> = (0..n).map(|i| (i * 3 + 2) % n).collect();
    let mut add = |row: &[(u32, f64)], r: f64| {
        for &(i, u) in row {
            let i = order[i as usize] as usize;
            plain.1[i] += u * r;
            for &(j, v) in row {
                plain.0[i][order[j as usize] as usize] += u * v;
            }
        }
    };
    let mut k = 0u32;
    let mut some = || {
        k += 1;
        f64::from(k * 7919 % 10_007) / 10_007.0 - 0.5
    };
    for p in 0..40u32 {
        let set: Vec<u32> = (0..1 + p % 4)
            .map(|a| (p % 5 + a * (1 + p % 2)) % n)
            .collect();
        let res: [f64; 4] = std::array::from_fn(|_| some());
        let mut row: Vec<(u32, [f64; 4])> = Vec::new();
        // Every unknown in two goes, as from the two pieces either side of a join.
        for &i in set.iter().chain(&set) {
            let d: [f64; 4] = std::array::from_fn(|_| some());
            rows.add(i, d);
            match row.iter_mut().find(|e| e.0 == i) {
                Some(e) => (0..4).for_each(|c| e.1[c] += d[c]),
                None => row.push((i, d)),
            }
        }
        rows.push(res);
        for c in 0..4 {
            add(
                &row.iter().map(|e| (e.0, e.1[c])).collect::<Vec<_>>(),
                res[c],
            );
        }
    }
    assert_eq!(rows.ends.len(), 20, "pixels alike share a set");
    let unit = 0.3;
    let prices = Prices {
        rows: vec![vec![(1, 0.5), (6, -0.25)], vec![(3, 1.5)]],
        values: vec![0.7, -0.2],
    };
    for (row, q) in prices.rows.iter().zip(&prices.values) {
        let root = |e: &(u32, f64)| (e.0, e.1 * f64::sqrt(unit));
        add(
            &row.iter().map(root).collect::<Vec<_>>(),
            q * f64::sqrt(unit),
        );
    }
    let (hess, grad) = normal(&rows, &prices, unit, &order, true).expect("few unknowns");
    for i in 0..n as usize {
        assert!((grad[i] - plain.1[i]).abs() < 1e-12, "gradient {i}");
        for j in 0..=i {
            let got = hess.get(i, j);
            assert!((got - plain.0[i][j]).abs() < 1e-12, "{i}, {j}: {got}");
        }
    }
}
