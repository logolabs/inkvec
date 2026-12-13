//! Deterministic elementary math functions backed by pure-Rust `libm`.
//!
//! Standard-library `f64`/`f32` transcendental methods (`hypot`, `sin`, `cos`, `atan2`,
//! `exp`, `ln`, `powf`, ...) delegate to the host OS `libm` (`libm.so.6` on Linux, UCRT on
//! Windows, libSystem on macOS). Different glibc/OS versions can differ by 1 ULP, which
//! cascades through contour tracing and curve fitting and breaks exact SVG contract hashes
//! across runner updates.
//!
//! Routing these operations through Rust `libm` removes their dependence on the
//! system math library. This module is shared internally by the Inkvec crates.

/// Extension trait providing deterministic, pure-Rust `libm`-backed transcendental math
/// on `f64` and `f32`.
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
