//! Exact Eliahou semigroup membership for the SHORTCUT period (the number of
//! halvings in the unshortened map), not odd steps plus halvings. The theorem
//! applies only when the cycle minimum is greater than 2^40.
//! All arithmetic fits in u64.
use rayon::prelude::*;

pub const BASE: u64 = 17_087_915;
pub const P: [u64; 2] = [301_994, 17_087_915];
pub const Q: [u64; 2] = [17_087_915, 85_137_581];
// Q^-1 (mod P), computed once rather than using Euclid for every candidate.
pub const INVERSE: [u64; 2] = [111_457, 6_306_641];
pub const CONDUCTOR: u64 = (P[0] - 1) * (Q[0] - 1);

pub fn residues(start: u64) -> [u64; 2] {
    std::array::from_fn(|i| {
        (((start as i128 - BASE as i128).rem_euclid(P[i] as i128) as u64) * INVERSE[i]) % P[i]
    })
}

pub fn valid(x: u64) -> bool {
    let Some(k) = x.checked_sub(BASE) else {
        return false;
    };
    k >= CONDUCTOR || (0..2).any(|i| ((k % P[i]) * INVERSE[i] % P[i]) * Q[i] <= k)
}

fn fill_chunk(start: u64, output: &mut [u32]) {
    let mut b = residues(start);
    for (offset, result) in output.iter_mut().enumerate() {
        let x = start + offset as u64;
        *result = u32::from(
            x >= BASE && {
                let k = x - BASE;
                k >= CONDUCTOR || b[0] * Q[0] <= k || b[1] * Q[1] <= k
            },
        );
        for i in 0..2 {
            b[i] += INVERSE[i];
            if b[i] >= P[i] {
                b[i] -= P[i];
            }
        }
    }
}

pub fn classify(start: u64, output: &mut [u32]) {
    // Coarse tasks avoid per-candidate scheduling and replace division with addition.
    output
        .par_chunks_mut(4096)
        .enumerate()
        .for_each(|(i, chunk)| {
            fill_chunk(start + (i * 4096) as u64, chunk);
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    // Independent reference using the original extended Euclidean formulation.
    fn egcd(a: i128, b: i128) -> (i128, i128, i128) {
        if b == 0 {
            (a, 1, 0)
        } else {
            let (g, x, y) = egcd(b, a % b);
            (g, y, x - a / b * y)
        }
    }
    fn reference(x: u64) -> bool {
        let k = x as i128 - BASE as i128;
        k >= 0
            && (0..2).any(|i| {
                let (p, q) = (P[i] as i128, Q[i] as i128);
                let inv = egcd(p, q).1.rem_euclid(q);
                k - p * (k * inv).rem_euclid(q) >= 0
            })
    }
    #[test]
    fn recurrence_matches_original_at_boundaries() {
        for start in [
            0,
            BASE - 1,
            BASE,
            BASE + P[0] - 2,
            u32::MAX as u64 - 32,
            190_692_761_478,
            BASE + CONDUCTOR - 64,
            u64::MAX - 8192,
        ] {
            let mut output = vec![0; 8193];
            classify(start, &mut output);
            for (i, actual) in output.into_iter().enumerate() {
                assert_eq!(
                    actual != 0,
                    reference(start + i as u64),
                    "x={}",
                    start + i as u64
                );
                assert_eq!(actual != 0, valid(start + i as u64));
            }
        }
    }
    #[test]
    fn sparse_and_random_values_match_original() {
        let mut x = 123456789u64;
        for _ in 0..20_000 {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
            let value = x % (BASE + CONDUCTOR * 2);
            assert_eq!(valid(value), reference(value));
        }
        assert!(valid(BASE));
        assert!(!valid(BASE + 1));
        assert!(valid(BASE + P[0]));
        assert!(valid(BASE + Q[1]));
    }
}
