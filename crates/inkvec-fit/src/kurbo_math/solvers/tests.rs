use super::{factor_quartic_inner, solve_cubic, solve_itp_fallible};

#[test]
fn cubic_handles_each_discriminant_and_degree_reduction() {
    for (coefficients, expected) in [
        ([-8.0, 0.0, 0.0, 1.0], &[2.0][..]),
        ([2.0, -3.0, 0.0, 1.0], &[-2.0, 1.0]),
        ([0.0, -1.0, 0.0, 1.0], &[-1.0, 0.0, 1.0]),
        ([-1.0, 0.0, 1.0, 0.0], &[-1.0, 1.0]),
    ] {
        let [c0, c1, c2, c3] = coefficients;
        let mut roots = solve_cubic(c0, c1, c2, c3);
        roots.sort_by(f64::total_cmp);
        assert_eq!(roots.len(), expected.len());
        for (&root, &expected) in roots.iter().zip(expected) {
            assert!((root - expected).abs() <= 1e-12, "{coefficients:?}: {root}");
        }
    }
}

#[test]
fn quartic_factors_reconstruct_coefficients() {
    assert!(factor_quartic_inner(-1.0, 5.0, -2.0, 12.0, false).is_none());
    for (expected, rescale) in [
        ([-2.0, -7.0, 20.0, -12.0], false),
        ([-2.0, 2.0, -7.0, 6.0], false),
        ([2.0, -3.0, -4.0, 4.0], false),
        ([-1.0111e54, 1.11111e106, -1.1101e157, 1e207], true),
    ] {
        let [a, b, c, d] = expected;
        let factors = factor_quartic_inner(a, b, c, d, rescale)
            .unwrap_or_else(|| panic!("factorisation failed for {expected:?}, rescale={rescale}"));
        let (x, y) = factors[0];
        let (u, v) = factors[1];
        let actual = [x + u, y + x * u + v, y * u + x * v, y * v];
        for (actual, expected) in actual.into_iter().zip(expected) {
            assert!((actual - expected).abs() <= 1e-11 * expected.abs().max(1.0));
        }
    }
}

#[test]
fn itp_keeps_a_bracket_and_accepts_an_exact_root() {
    for target in [0.125, 0.5, 0.875] {
        let (left, right) = solve_itp_fallible(
            |x| Ok::<_, core::convert::Infallible>(x * x - target * target),
            0.0,
            1.0,
            1e-10,
            1,
            0.2,
            -target * target,
            1.0 - target * target,
        )
        .unwrap();
        assert!(left <= target && target <= right);
        assert!(right - left <= 2e-10);
    }
    assert_eq!(
        solve_itp_fallible(|_| Ok::<_, ()>(0.0), 0.0, 1.0, 1e-10, 1, 0.2, -1.0, 1.0),
        Ok((0.5, 0.5)),
    );
}
