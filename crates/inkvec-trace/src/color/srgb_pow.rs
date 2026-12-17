//! Fixed-exponent power for the nonlinear sRGB encoding branch.
use core::num::Wrapping;

const EXPONENT: f64 = (1.0_f32 / 2.4_f32) as f64;
const FRACTION_BITS: u32 = 23;
const BITS_PER_BIN: u32 = 19;
const BIN_SIZE: u32 = 1 << BITS_PER_BIN;
const BINS_PER_OCTAVE: usize = 16;
const FIRST_BIN: u32 = (1.0_f32 / 512.0).to_bits() >> BITS_PER_BIN;
const TABLE_SIZE: usize = 256;

// (1 + (i + 1/2) / 16)^EXPONENT, rounded to f64.
const MIDPOINT_POWERS: [f64; BINS_PER_OCTAVE] = [
    1.012904072299887,
    1.0380442340877722,
    1.0623596326686957,
    1.0859198231205867,
    1.1087852712177997,
    1.1310089220831956,
    1.1526374383974718,
    1.1737121892545876,
    1.1942700482725288,
    1.214344043978768,
    1.2339638944919453,
    1.253156450641575,
    1.2719460659412465,
    1.2903549076148422,
    1.3084032197339133,
    1.3261095471575801,
];

// 2^(e * EXPONENT) for e = -9 through 0, rounded to f64.
const OCTAVE_POWERS: [f64; 10] = [
    0.07432544929378058,
    0.09921257121327458,
    0.13243289317825535,
    0.17677670260012934,
    0.235968586294584,
    0.314980271149281,
    0.4204482163122224,
    0.5612310318837341,
    0.7491535435968611,
    1.0,
];

#[derive(Clone, Copy)]
struct Bin {
    inv_midpoint: f64,
    power: f64,
}

const fn bins() -> [Bin; TABLE_SIZE] {
    let mut out = [Bin {
        inv_midpoint: 0.0,
        power: 0.0,
    }; TABLE_SIZE];
    let mut index = 0;
    while index < OCTAVE_POWERS.len() * BINS_PER_OCTAVE {
        let bin = index % BINS_PER_OCTAVE;
        let significand = (1 << FRACTION_BITS) + bin as u32 * BIN_SIZE + BIN_SIZE / 2;
        out[index] = Bin {
            inv_midpoint: 1.0 / significand as f64,
            power: OCTAVE_POWERS[index / BINS_PER_OCTAVE] * MIDPOINT_POWERS[bin],
        };
        index += 1;
    }
    out
}

static BINS: [Bin; TABLE_SIZE] = bins();

const C2: f64 = EXPONENT * (EXPONENT - 1.0) / 2.0;
const C3: f64 = C2 * (EXPONENT - 2.0) / 3.0;
const C4: f64 = C3 * (EXPONENT - 3.0) / 4.0;
const C5: f64 = C4 * (EXPONENT - 4.0) / 5.0;

/// Computes `c^(1/2.4)` on the nonlinear sRGB interval `(0.0031308, 1]`.
///
/// Reduce to the midpoint of a bin and approximate `(1 + z)^EXPONENT` with
/// the first six terms of its binomial series. Here `|z| < 1/32`, so the
/// truncation error is far below one f32 ULP. Every operation uses fixed
/// round-to-nearest arithmetic, with no dependency on host math functions.
#[inline]
pub(super) fn encode_power(c: f32) -> f32 {
    let bits = c.to_bits();
    let index = (Wrapping(bits >> BITS_PER_BIN) - Wrapping(FIRST_BIN)).0;
    let bin = BINS[index as usize & (TABLE_SIZE - 1)];
    let delta = (bits & (BIN_SIZE - 1)) as i32 - (BIN_SIZE / 2) as i32;
    let z = delta as f64 * bin.inv_midpoint;
    let z2 = z * z;
    let a = 1.0 + EXPONENT * z;
    let b = C2 + C3 * z;
    let d = C4 + C5 * z;
    (bin.power * (a + z2 * (b + z2 * d))) as f32
}

#[cfg(test)]
mod tests {
    use inkvec_core::math::DetMath;

    use super::super::linear_to_srgb;
    use super::*;

    #[test]
    fn encode_power_is_accurate_across_nonlinear_interval() {
        let start = 0.003_130_8_f32.to_bits() + 1;
        let end = 1.0_f32.to_bits();
        let mut previous = 0.0;
        for bits in (start..end).step_by(347).chain([end]) {
            let input = f32::from_bits(bits);
            let power = encode_power(input);
            let reference = input.det_powf(EXPONENT as f32);
            assert!(power >= previous, "{input}");
            assert!(
                power.to_bits().abs_diff(reference.to_bits()) <= 1,
                "{input}"
            );
            previous = power;
        }
    }

    #[test]
    fn encode_keeps_the_linear_branch_and_out_of_range_behavior() {
        let cutover = 0.003_130_8_f32;
        for input in [-1.0, -0.0, cutover] {
            assert_eq!(linear_to_srgb(input).to_bits(), (input * 12.92).to_bits());
        }
        assert_eq!(linear_to_srgb(1.0), 1.055_f32 - 0.055);
        assert_eq!(
            linear_to_srgb(2.0),
            1.055 * 2.0_f32.det_powf(EXPONENT as f32) - 0.055
        );
        assert_eq!(linear_to_srgb(f32::INFINITY), f32::INFINITY);
        assert!(linear_to_srgb(f32::NAN).is_nan());
    }
}
