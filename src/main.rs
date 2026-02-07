#![feature(f128)]

use std::convert::From;
use rayon::prelude::*;

struct BitArray {
    data: Vec<u64>,
    len: usize,
}

impl From<Vec<bool>> for BitArray {
    fn from(value: Vec<bool>) -> BitArray {
        let mut this = Self {
            data: Vec::with_capacity((value.len() + 63) / 64),
            len: value.len(),
        };

        for (i, elem) in value.iter().enumerate() {
            this.set(i, *elem);
        }

        this
    }
}

impl BitArray {
    #[inline(always)]
    fn set(&mut self, i: usize, value: bool) -> Option<()> {
        if i > self.len { return None; }

        if value {
            self.data[i >> 6] |= 1 << (i as u8 & 63);
        } else {
            self.data[i >> 6] &= !(1 << (i as u8 & 63));
        }

        Some(())
    }

    #[inline]
    fn get(&self, i: usize) -> Option<bool> {
        if i > self.len { return None; }

        Some((self.data[i >> 6] & (1 << (i as u8 & 63))) != 0)
    }

    fn count_ones(&self) -> u32 {
        self.data.iter().fold(0u32, |acc, val| acc + val.count_ones())
    }

    fn count_zeroes(&self) -> u32 {
        self.len as u32 - self.count_ones()
    }
}

struct Loop {
    // 1 corresponds to 3x + 1
    // 0 corresponds to x/2
    characteristic: BitArray,
}

impl Loop {
    // computes the largest possible number to have a characteristic loop with this number of ones
    // and zeroes
    // returns the power to which 2 must be raised
    // MUST be greater than 71 (although checking up to 70.99 due to the possibility of error) for it to be a candidate (all numbers up to 2^71 checked)
    // returns None if impossible
    // we want to check candidates where this returns Some(n) where n > 70
    fn max_possible(zeroes: f128, ones: f128) -> Option<f64> {
        if 3.0_f128.ln() * ones > 2.0_f128.ln() * zeroes { return None; }

        // assuming each 3x + 1 is followed by on x/2, that's a 1.5 times increase in magnitude, so
        // applied to all 1s, that gives an upper bound for total increase from supply of ones to 1.5 *
        // (n + (n - 1) + (n - 2) + ... + 2 + 1) = 1.5 \sum_{k = 1}^n k = \frac{3}{4}n(n + 1) where n is the
        // number of ones
        let upper_bound_mag_increase_plus_ones = (3.0_f128 / 4.0_f128 * ones * (ones + 1.0_f128));

        // this value is relative to the over all magnitude
        let mag_decrease_inproportionality = (ones * 3.0_f128.log2() - zeroes).exp2();

        Some((upper_bound_mag_increase_plus_ones * (1.0_f128 / mag_decrease_inproportionality)).log2() as f64)
    }
}

use std::i128;

const P1: i128 = 301_994;
const Q1: i128 = 17_087_915;

const P2: i128 = 17_087_915;
const Q2: i128 = 85_137_581;

const BASE: i128 = 17_087_915;

/// Extended Euclidean algorithm
fn egcd(a: i128, b: i128) -> (i128, i128, i128) {
    if b == 0 {
        (a, 1, 0)
    } else {
        let (g, x, y) = egcd(b, a % b);
        (g, y, x - (a / b) * y)
    }
}

/// Modular inverse of a mod m (assuming gcd(a, m) = 1)
fn modinv(a: i128, m: i128) -> i128 {
    let (_, x, _) = egcd(a, m);
    ((x % m) + m) % m
}

/// Test if k ∈ ⟨p, q⟩
fn in_semigroup(k: i128, p: i128, q: i128) -> bool {
    if k < 0 {
        return false;
    }

    let inv_p = modinv(p, q);
    let a = (k * inv_p).rem_euclid(q);
    k - p * a >= 0
}

/// Full membership test for x = m + n
fn valid_x(x: i128) -> bool {
    if x < BASE {
        return false;
    }

    let k = x - BASE;

    // Case 1: c = 0
    if in_semigroup(k, P1, Q1) {
        return true;
    }

    // Case 2: a = 0
    if in_semigroup(k, P2, Q2) {
        return true;
    }

    false
}

fn possible_ones(zeroes: i128) -> impl Iterator<Item= i128> {
    // based off of Eliahou, 1993 proof that p = 301994a + 17087915b + 85137581c
    // where b >= 1 and ac = 0
    /*fn assume_a(x: i128, min: i128, max: i128, mut result: &mut Vec<i128>) {
        if x >= min { result.push(x); }

        if x + A <= max { assume_a(x + A, min, max, &mut result); }
        if x + B <= max { assume_a(x + B, min, max, &mut result); }
    }

    fn assume_c(x: i128, min: i128, max: i128, mut result: &mut Vec<i128>) {
        if x >= min { result.push(x); }

        if x + B <= max { assume_c(x + B, min, max, &mut result); }
        if x + C <= max { assume_c(x + C, min, max, &mut result); }
    }

    fn no_assume(x: i128, min: i128, max: i128, mut result: &mut Vec<i128>) {
        if x >= min { result.push(x); }

        if x + A <= max { assume_a(x + A, min, max, &mut result); }
        if x + B <= max { no_assume(x + B, min, max, &mut result); }
        if x + C <= max { assume_c(x + C, min, max, &mut result); }
    }*/

    //let mut result = Vec::new();

    let min = zeroes;

    //no_assume(B, min, max, &mut result);

    //result
    (min..).filter(move |ones| valid_x(*ones + zeroes))
}

fn possible_zeroes(ones: i128) -> impl DoubleEndedIterator<Item=i128> {
    let min = 73 + ((ones as f128 * f128::ln(3.0) - f128::log2(3.0 * (ones as f128) * ((ones + 1) as f128))).floor() as i128);
    let max = (f128::ln(3.0) / f128::ln(2.0) * (ones as f128)).floor() as i128;

    (min..max).filter(move |zeroes| valid_x(*zeroes + ones))
}

fn main() -> anyhow::Result<()> {
    use std::fs::File;
    use std::io::prelude::*;

    let mut file = File::open("highest_ones")?;
    let mut contents = String::new();
    file.read_to_string(&mut contents)?;

    let base: i128 = contents.trim().parse()?;

    drop(file);

    let now = std::time::Instant::now();

    for i in 0i128.. {
        ((base + i * (1 << 6))..(base + (i + 1) * (1 << 6))).into_par_iter().for_each(|ones /*zeroes*/| {
            /*for ones in possible_ones(zeroes) {
                let Some(n) = Loop::max_possible(zeroes as f128, ones as f128) else { break; };

                if n > 70.99 { println!("({zeroes}, {ones}), yields n = {n}"); }
            }*/

            for zeroes in possible_zeroes(ones).rev() {
                let Some(n) = Loop::max_possible(zeroes as f128, ones as f128) else { break; };

                if n > 70.99 { 
                    println!("({zeroes}, {ones}), yields n = {n}");

                    let mut file = File::open("found_possibilities").unwrap();
                    file.write_all(format!("({zeroes}, {ones}), yields n = {n}").as_bytes()).unwrap();
                }
            q
        });

        if i % 100000 == 0 {
            let ones = base + (i + 1) * (1 << 6) - 1;
            println!("got up to ones = {ones}");
            let min_zeroes = 73 + ((ones as f128 * f128::ln(3.0) - f128::log2(3.0 * (ones as f128) * ((ones + 1) as f128))).floor() as i128);
            println!("handled all loops up to {}", ones + min_zeroes);

            let mut file = File::create("highest_ones")?;
            file.write_all(format!("{ones}").as_bytes())?;
        }
    }

    Ok(())
}
