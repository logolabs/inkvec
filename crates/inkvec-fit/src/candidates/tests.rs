use super::*;

#[test]
fn host_math_moment_solver_with_varying_degree() {
    // Perpendicular start tangent cancels the quartic coefficient. The
    // other angle keeps it nonzero for the same signed moments.
    for th0 in [std::f64::consts::FRAC_PI_2, 0.7] {
        let mut fitted = false;
        for area in [-0.25, -0.1, 0.1, 0.25] {
            for mx in [-0.12, -0.03, 0.03, 0.12] {
                for (d0, d1) in arms_from_moments(th0, -0.45, area, mx).iter() {
                    assert!(d0.is_finite() && d1.is_finite());
                    assert!(d0 >= 0.0 && d1 >= 0.0);
                    println!(
                        "inkvec-fit-value: {:016x} {:016x}",
                        d0.to_bits(),
                        d1.to_bits()
                    );
                    fitted = true;
                }
            }
        }
        assert!(fitted, "no candidates for start tangent {th0}");
    }
}

#[test]
fn test_unit_and_edge_terms() {
    let v = Vec2 { x: 3.0, y: 4.0 };
    let u = unit(v).unwrap();
    assert!((u.norm() - 1.0).abs() < 1e-9);
    assert!((u.x - 0.6).abs() < 1e-9);
    assert!((u.y - 0.8).abs() < 1e-9);

    let (a, x, y) = edge_terms(Point::new(0.0, 0.0), Point::new(2.0, 2.0));
    assert!(a > 0.0 && x > 0.0 && y > 0.0);
}

#[test]
fn test_circle_prefix_and_bow_penalty() {
    let pts = vec![
        Point::new(0.0, 0.0),
        Point::new(1.0, 1.0),
        Point::new(2.0, 0.0),
    ];
    let sigmas = vec![0.1, 0.1, 0.1];
    let pre = CirclePrefix::new(&pts, &sigmas);
    let fit = pre.fit(0, 2);
    assert!(fit.is_some());

    let penalty = bow_penalty(10.0, 1.0, 5);
    assert!(penalty > 0.0);
}

#[test]
fn test_dist2_lanes_is_dist2_from_bit_for_bit() {
    let mut st = 3u64;
    let mut rnd = || {
        st = st
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (st >> 11) as f64 / (1u64 << 53) as f64
    };
    for case in 0..400 {
        let mut pt = || Point::new(40.0 * rnd() - 20.0, 40.0 * rnd() - 20.0);
        let (p0, p1, p2, p3) = (pt(), pt(), pt(), pt());
        // Degenerate curves too: every control point on one spot (a vanishing
        // derivative everywhere), and cusps where two coincide.
        let cb = match case % 5 {
            0 => Cubic {
                p0,
                p1: p0,
                p2: p0,
                p3: p0,
            },
            1 => Cubic { p0, p1: p0, p2, p3 },
            _ => Cubic { p0, p1, p2, p3 },
        };
        let mut p = [Point::new(0.0, 0.0); LANES];
        let mut t = [0.0; LANES];
        for q in 0..LANES {
            p[q] = Point::new(40.0 * rnd() - 20.0, 40.0 * rnd() - 20.0);
            // Starts outside [0, 1] and exactly on its ends as well as inside it.
            t[q] = match (case + q) % 4 {
                0 => 0.0,
                1 => 1.0,
                2 => 1.4 * rnd() - 0.2,
                _ => rnd(),
            };
        }
        let lanes = cb.dist2_lanes(&p, &t);
        for q in 0..LANES {
            assert_eq!(lanes[q].to_bits(), cb.dist2_from(p[q], t[q]).to_bits());
        }
    }
}

/// The integer sample index is the floating-point one it replaced, for every span the
/// fitter can sample (decimated rings stay far below 20,000 points).
#[test]
fn integer_sample_offset_is_the_float_floor() {
    for interior in 1..20_000usize {
        let count = interior.min(MAX_RESIDUAL_SAMPLES);
        for m in 0..count {
            let float = (((m as f64 + 0.5) * interior as f64) / count as f64).floor() as usize;
            assert_eq!(
                sample_offset(m, interior, count),
                float,
                "{m} of {interior}"
            );
        }
    }
}
