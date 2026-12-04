//! Certified necessary conditions for positive Collatz cycles.
//!
//! n counts 3x+1 steps; z counts ALL x/2 steps (including those after odd steps).
//! Multiplying a cycle's odd-to-odd equations gives
//!   2^z / 3^n = product_i (1 + 1/(3 a_i)).
//! Thus a cycle with every a_i > M must satisfy
//!   0 < z ln 2 - n ln 3 < n ln(1 + 1/(3M)).
//! All decisions below use integer enclosures, not floating-point logarithms.
use anyhow::{Result, bail, ensure};
use num_bigint::BigUint;
use std::ops::RangeInclusive;

pub const DEFAULT_MIN_ELEMENT: u128 = 1 << 71;
// Hercher (2023), Corollary 29: X_0 >= 3*2^69 implies K > 1.375*10^11.
// https://cs.uwaterloo.ca/journals/JIS/VOL26/Hercher/hercher5.pdf (p. 20)
pub const HERCHER_VERIFICATION_BOUND: u128 = 3 << 69;
pub const HERCHER_EXCLUDED_ONES: u64 = 137_500_000_000;
const PRECISION: usize = 256;

#[derive(Clone)]
struct Interval {
    lo: BigUint,
    hi: BigUint,
}

/// Enclose S*ln((q+1)/(q-1)), using 2*atanh(1/q), for integer q >= 2.
/// Each floored series term loses <1 unit. After r terms the scaled tail is <
/// 2*S*q^2 / ((2r+1)*q^(2r+1)*(q^2-1)). Stop when that bound is <1.
fn log_interval(q: BigUint, scale: &BigUint) -> Interval {
    assert!(q >= BigUint::from(2u32));
    let square = &q * &q;
    let tail_numerator = (scale * &square) << 1usize;
    let square_minus_one = &square - 1u32;
    let mut power = q;
    let mut sum = BigUint::from(0u32);
    let mut terms = 0u32;
    loop {
        sum += (scale << 1usize) / (&power * (2 * terms + 1));
        terms += 1;
        power *= &square;
        let tail_denominator = &power * (2 * terms + 1) * &square_minus_one;
        if tail_numerator < tail_denominator {
            return Interval {
                hi: &sum + terms + 1u32,
                lo: sum,
            };
        }
    }
}

pub struct Bounds {
    min_element: u128,
    bits: usize,
    scale: BigUint,
    ln2: Interval,
    ln3: Interval,
    correction: Interval,
}

enum Decision {
    Excluded,
    Possible(BigUint),
    Refine,
}

impl Bounds {
    pub fn new(min_element: u128) -> Self {
        Self::with_precision(min_element, PRECISION)
    }

    fn with_precision(min_element: u128, bits: usize) -> Self {
        assert!(min_element > 0);
        let scale = BigUint::from(1u32) << bits;
        // (q+1)/(q-1) = 1+1/(3M) for q=6M+1; BigUint avoids u128 overflow.
        let correction = log_interval(BigUint::from(min_element) * 6u32 + 1u32, &scale);
        Self {
            min_element,
            bits,
            ln2: log_interval(BigUint::from(3u32), &scale),
            ln3: log_interval(BigUint::from(2u32), &scale),
            correction,
            scale,
        }
    }

    /// Eliahou's semigroup theorem assumes min(cycle) > 2^40.
    pub fn use_semigroup(&self) -> bool {
        self.min_element >= 1u128 << 40
    }

    /// First odd-step count not excluded by the published verification-based
    /// bound. M is assumed to be a verified convergence floor for this rule.
    pub fn first_possible_ones(&self) -> u64 {
        if self.min_element >= HERCHER_VERIFICATION_BOUND {
            HERCHER_EXCLUDED_ONES + 1
        } else {
            1
        }
    }

    /// A conservative inclusive enclosure of the automatic zero-count window.
    /// Final classification removes any extra endpoint introduced by rounding.
    pub fn zeroes(&self, ones: u64) -> Result<Option<RangeInclusive<u64>>> {
        ensure!(ones > 0, "ones must be positive");
        if ones < self.first_possible_ones() {
            return Ok(None);
        }
        let first = (&self.ln3.lo * ones) / &self.ln2.hi + 1u32;
        let last = ((&self.ln3.hi + &self.correction.hi) * ones) / &self.ln2.lo;
        ensure!(
            last <= BigUint::from(u64::MAX),
            "automatic zero-count window exceeds u64; reduce --start/--count"
        );
        if first > last {
            return Ok(None);
        }
        Ok(Some(u64::try_from(first)?..=u64::try_from(last)?))
    }

    fn decide(&self, ones: u64, zeroes: u64) -> Decision {
        if ones < self.first_possible_ones() {
            return Decision::Excluded;
        }
        // Exact equality at M=1: (3+1/M)^n = 2^(2n). Strict m>M excludes it.
        if self.min_element == 1 && zeroes as u128 >= 2 * ones as u128 {
            return Decision::Excluded;
        }
        let odd_lo = &self.ln3.lo * ones;
        let odd_hi = &self.ln3.hi * ones;
        let even_lo = &self.ln2.lo * zeroes;
        let even_hi = &self.ln2.hi * zeroes;
        if even_hi <= odd_lo {
            return Decision::Excluded;
        }
        if even_lo <= odd_hi {
            return Decision::Refine;
        }
        let delta_lo = even_lo - odd_hi;
        let delta_hi = even_hi - odd_lo;
        if delta_lo >= &self.correction.hi * ones {
            return Decision::Excluded;
        }
        if delta_hi >= &self.correction.lo * ones {
            return Decision::Refine;
        }
        // ln(1+t) < t gives m < n/(3*delta). This rounded-up-in-effect
        // integer certificate is a safe (slightly weaker) upper bound on m.
        Decision::Possible((&self.scale * ones) / (delta_lo * 3u32))
    }

    /// Return a certified integer upper bound on a surviving cycle's minimum.
    /// Passing is only a necessary condition, not existence of an integer cycle.
    pub fn candidate(&self, ones: u64, zeroes: u64) -> Result<Option<BigUint>> {
        let mut decision = self.decide(ones, zeroes);
        let mut bits = self.bits;
        loop {
            match decision {
                Decision::Excluded => return Ok(None),
                Decision::Possible(upper) => return Ok(Some(upper)),
                Decision::Refine => {
                    bits *= 2;
                    if bits > 4096 {
                        bail!(
                            "could not certify boundary for ones={ones}, zeroes={zeroes}; checkpoint not advanced past this row"
                        );
                    }
                    decision = Self::with_precision(self.min_element, bits).decide(ones, zeroes);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Independent exact oracle: 3^n < 2^z < (3+1/M)^n, clearing denominators.
    fn exact(n: u32, z: u32, m: u128) -> bool {
        let two = BigUint::from(1u32) << z;
        two > BigUint::from(3u32).pow(n)
            && two * BigUint::from(m).pow(n) < (BigUint::from(m) * 3u32 + 1u32).pow(n)
    }

    #[test]
    fn automatic_windows_and_decisions_match_exact_powers() {
        for m in [1, 2, 3, 10, 100, 1 << 40, DEFAULT_MIN_ELEMENT, u128::MAX] {
            let bounds = Bounds::new(m);
            for n in 1..=50 {
                let window = bounds.zeroes(n).unwrap();
                for z in 0..=101 {
                    let expected = exact(n as u32, z as u32, m);
                    let result = bounds.candidate(n, z).unwrap();
                    assert_eq!(result.is_some(), expected, "n={n}, z={z}, M={m}");
                    if expected {
                        assert!(window.as_ref().unwrap().contains(&z));
                        assert!(result.unwrap() >= BigUint::from(m));
                    }
                }
            }
        }
    }

    #[test]
    fn known_convergents_and_correct_length_convention() {
        let bounds = Bounds::new(DEFAULT_MIN_ELEMENT);
        let (n, z, upper) = (137_528_045_312, 217_976_794_617, "51012555828807148352152");
        assert_eq!(bounds.zeroes(n).unwrap(), Some(z..=z));
        assert_eq!(bounds.candidate(n, z).unwrap().unwrap().to_string(), upper);
        assert!(crate::membership::valid(z));
        assert!(!crate::membership::valid(n + z));
        assert!(bounds.candidate(n, z - 1).unwrap().is_none());
        assert!(bounds.candidate(n, z + 1).unwrap().is_none());
        assert!(bounds.candidate(190_537, 301_994).unwrap().is_none());
        assert!(bounds.candidate(10_781_274, 17_087_915).unwrap().is_none());
        assert!(bounds.zeroes(1).unwrap().is_none());
        assert!(bounds.zeroes(u64::MAX).is_err());
    }

    #[test]
    fn hercher_exclusion_respects_verification_and_odd_step_boundaries() {
        let (n, z) = (72_057_431_991, 114_208_327_604);
        let weaker = Bounds::new(HERCHER_VERIFICATION_BOUND - 1);
        assert_eq!(weaker.first_possible_ones(), 1);
        assert_eq!(weaker.zeroes(n).unwrap(), Some(z..=z));
        assert_eq!(
            weaker.candidate(n, z).unwrap().unwrap().to_string(),
            "4358487209795430953242"
        );
        for m in [
            HERCHER_VERIFICATION_BOUND,
            HERCHER_VERIFICATION_BOUND + 1,
            DEFAULT_MIN_ELEMENT,
        ] {
            let bounds = Bounds::new(m);
            assert_eq!(bounds.first_possible_ones(), HERCHER_EXCLUDED_ONES + 1);
            assert!(bounds.zeroes(n).unwrap().is_none());
            assert!(bounds.candidate(n, z).unwrap().is_none());
            for n in [HERCHER_EXCLUDED_ONES - 1, HERCHER_EXCLUDED_ONES] {
                assert!(bounds.zeroes(n).unwrap().is_none());
                assert!(matches!(bounds.decide(n, z), Decision::Excluded));
            }
            // At coarse precision, product arithmetic needs refinement. This
            // distinguishes the first allowed count from an early exclusion.
            let coarse = Bounds::with_precision(m, 32);
            assert!(matches!(
                coarse.decide(HERCHER_EXCLUDED_ONES + 1, 217_932_343_851),
                Decision::Refine
            ));
        }
    }

    #[test]
    fn precision_refinement_and_equality_are_safe() {
        let coarse = Bounds::with_precision(DEFAULT_MIN_ELEMENT, 32);
        assert!(matches!(
            coarse.decide(137_528_045_312, 217_976_794_617),
            Decision::Refine
        ));
        assert!(
            coarse
                .candidate(137_528_045_312, 217_976_794_617)
                .unwrap()
                .is_some()
        );
        assert!(Bounds::new(1).candidate(1, 2).unwrap().is_none());
        assert!(Bounds::new(1).candidate(100, 200).unwrap().is_none());
    }

    #[test]
    fn semigroup_farey_bracket_is_valid_above_two_to_40() {
        let bounds = Bounds::new(1 << 40);
        // Neighboring fractions A=301994/190537, B=17087915/10781274,
        // C=85137581/53715833 have determinant 1. Every integer pair inside
        // (C,A) is a nonnegative integer combination of (A,B) or (B,C),
        // using B at least once. This independently checks the filter's scope.
        assert_eq!(301_994u64 * 10_781_274 - 17_087_915u64 * 190_537, 1);
        assert_eq!(17_087_915u64 * 53_715_833 - 85_137_581u64 * 10_781_274, 1);
        assert!(&bounds.ln3.lo * 53_715_833u64 > &bounds.ln2.hi * 85_137_581u64);
        assert!(
            (&bounds.ln3.hi + &bounds.correction.hi) * 190_537u64 < &bounds.ln2.lo * 301_994u64
        );
        assert!(bounds.use_semigroup());
        assert!(!Bounds::new((1 << 40) - 1).use_semigroup());
    }
}
