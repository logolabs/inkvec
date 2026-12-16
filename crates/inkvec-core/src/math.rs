//! Deterministic elementary math functions.
//!
//! Standard-library `f64`/`f32` transcendental methods (`hypot`, `sin`, `cos`, `atan2`,
//! `exp`, `ln`, `powf`, ...) delegate to the host OS `libm` (`libm.so.6` on Linux, UCRT on
//! Windows, libSystem on macOS). Different glibc/OS versions can differ by 1 ULP, which
//! cascades through contour tracing and curve fitting and breaks exact SVG contract hashes
//! across runner updates.
//!
//! Routing these operations through Rust `libm` removes their dependence on the
//! system math library. This module is shared internally by the Inkvec crates.

/// Extension trait providing deterministic elementary math on `f64` and `f32`.
pub trait DetMath: Copy {
    /// Euclidean hypotenuse `sqrt(self^2 + other^2)` without undue overflow or underflow.
    fn det_hypot(self, other: Self) -> Self;
    /// Sine (radians).
    fn det_sin(self) -> Self;
    /// Cosine (radians).
    fn det_cos(self) -> Self;
    /// Simultaneous sine and cosine `(sin(self), cos(self))` (radians).
    fn det_sin_cos(self) -> (Self, Self);
    /// Tangent (radians).
    fn det_tan(self) -> Self;
    /// Arcsine (radians).
    fn det_asin(self) -> Self;
    /// Arccosine (radians).
    fn det_acos(self) -> Self;
    /// Arctangent (radians).
    fn det_atan(self) -> Self;
    /// Four-quadrant arctangent `atan2(self, other)` (radians).
    fn det_atan2(self, other: Self) -> Self;
    /// Hyperbolic tangent.
    fn det_tanh(self) -> Self;
    /// Exponential `e^self`.
    fn det_exp(self) -> Self;
    /// Natural logarithm `ln(self)`.
    fn det_ln(self) -> Self;
    /// Base-2 logarithm `log2(self)`.
    fn det_log2(self) -> Self;
    /// Base-10 logarithm `log10(self)`.
    fn det_log10(self) -> Self;
    /// Floating-point power `self^n`.
    fn det_powf(self, n: Self) -> Self;
    /// Cube root `cbrt(self)`.
    fn det_cbrt(self) -> Self;
}

impl DetMath for f64 {
    #[inline]
    fn det_hypot(self, other: Self) -> Self {
        let sum = self * self + other * other;
        if sum.is_normal() {
            return sum.sqrt();
        }
        if self == 0.0 && other == 0.0 {
            return 0.0;
        }
        // libm scales extreme magnitudes and handles infinity and NaN.
        libm::hypot(self, other)
    }

    #[inline]
    fn det_sin(self) -> Self {
        libm::sin(self)
    }

    #[inline]
    fn det_cos(self) -> Self {
        libm::cos(self)
    }

    #[inline]
    fn det_sin_cos(self) -> (Self, Self) {
        libm::sincos(self)
    }

    #[inline]
    fn det_tan(self) -> Self {
        libm::tan(self)
    }

    #[inline]
    fn det_asin(self) -> Self {
        libm::asin(self)
    }

    #[inline]
    fn det_acos(self) -> Self {
        libm::acos(self)
    }

    #[inline]
    fn det_atan(self) -> Self {
        libm::atan(self)
    }

    #[inline]
    fn det_atan2(self, other: Self) -> Self {
        libm::atan2(self, other)
    }

    #[inline]
    fn det_tanh(self) -> Self {
        libm::tanh(self)
    }

    #[inline]
    fn det_exp(self) -> Self {
        libm::exp(self)
    }

    #[inline]
    fn det_ln(self) -> Self {
        libm::log(self)
    }

    #[inline]
    fn det_log2(self) -> Self {
        libm::log2(self)
    }

    #[inline]
    fn det_log10(self) -> Self {
        libm::log10(self)
    }

    #[inline]
    fn det_powf(self, n: Self) -> Self {
        libm::pow(self, n)
    }

    #[inline]
    fn det_cbrt(self) -> Self {
        libm::cbrt(self)
    }
}

impl DetMath for f32 {
    #[inline]
    fn det_hypot(self, other: Self) -> Self {
        libm::hypotf(self, other)
    }

    #[inline]
    fn det_sin(self) -> Self {
        libm::sinf(self)
    }

    #[inline]
    fn det_cos(self) -> Self {
        libm::cosf(self)
    }

    #[inline]
    fn det_sin_cos(self) -> (Self, Self) {
        libm::sincosf(self)
    }

    #[inline]
    fn det_tan(self) -> Self {
        libm::tanf(self)
    }

    #[inline]
    fn det_asin(self) -> Self {
        libm::asinf(self)
    }

    #[inline]
    fn det_acos(self) -> Self {
        libm::acosf(self)
    }

    #[inline]
    fn det_atan(self) -> Self {
        libm::atanf(self)
    }

    #[inline]
    fn det_atan2(self, other: Self) -> Self {
        libm::atan2f(self, other)
    }

    #[inline]
    fn det_tanh(self) -> Self {
        libm::tanhf(self)
    }

    #[inline]
    fn det_exp(self) -> Self {
        libm::expf(self)
    }

    #[inline]
    fn det_ln(self) -> Self {
        libm::logf(self)
    }

    #[inline]
    fn det_log2(self) -> Self {
        libm::log2f(self)
    }

    #[inline]
    fn det_log10(self) -> Self {
        libm::log10f(self)
    }

    #[inline]
    fn det_powf(self, n: Self) -> Self {
        libm::powf(self, n)
    }

    #[inline]
    fn det_cbrt(self) -> Self {
        libm::cbrtf(self)
    }
}

#[cfg(test)]
mod tests {
    use super::DetMath;

    #[test]
    fn hypot_keeps_special_values_and_extreme_magnitudes() {
        assert_eq!((-0.0_f64).det_hypot(0.0).to_bits(), 0);
        assert_eq!((-3.0_f64).det_hypot(4.0), 5.0);
        assert_eq!(f64::INFINITY.det_hypot(f64::NAN), f64::INFINITY);
        assert_eq!(f64::NAN.det_hypot(f64::NEG_INFINITY), f64::INFINITY);
        assert!(f64::NAN.det_hypot(1.0).is_nan());
        assert_eq!(f64::MAX.det_hypot(f64::MAX), f64::INFINITY);

        let tiny = f64::from_bits(1);
        for (x, y) in [
            (tiny, tiny),
            (f64::MIN_POSITIVE, f64::MIN_POSITIVE),
            (1e-161, 1e-161),
            (f64::MAX / 2.0, f64::MAX / 2.0),
            (f64::MAX, tiny),
        ] {
            assert_eq!(x.det_hypot(y), libm::hypot(x, y));
        }
    }

    #[test]
    fn hypot_matches_libm_within_two_ulps_across_exponents() {
        let mut state = 0x872f_6d83_00a1_27fe_u64;
        let mut sample = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            f64::from_bits(state)
        };
        for _ in 0..100_000 {
            let (x, y) = (sample(), sample());
            if x.is_finite() && y.is_finite() {
                let got = x.det_hypot(y);
                let reference = libm::hypot(x, y);
                assert!(got.to_bits().abs_diff(reference.to_bits()) <= 2, "{x} {y}");
            }
        }
    }
}
