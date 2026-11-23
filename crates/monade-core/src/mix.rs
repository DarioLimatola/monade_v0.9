//! Fast deterministic hashing for the internal tables, and the integer logarithm.
//!
//! The tables of the mind use a fixed hasher, so the same input always gives the
//! same tables on every machine (the standard hasher is randomised per process).
//! BLAKE3 stays reserved to the seed and to identity ([`crate::space`]).

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

/// The finaliser of SplitMix64: a fast bijective mix of 64 bits.
pub const fn mix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// A fixed, fast hasher (multiply and rotate, then [`mix64`] at the end).
#[derive(Default, Clone, Copy)]
pub struct FixedHasher(u64);

impl Hasher for FixedHasher {
    fn finish(&self) -> u64 {
        mix64(self.0)
    }

    fn write(&mut self, bytes: &[u8]) {
        for chunk in bytes.chunks(8) {
            let mut b = [0u8; 8];
            b[..chunk.len()].copy_from_slice(chunk);
            self.write_u64(u64::from_le_bytes(b));
        }
    }

    fn write_u8(&mut self, i: u8) {
        self.write_u64(u64::from(i));
    }

    fn write_u16(&mut self, i: u16) {
        self.write_u64(u64::from(i));
    }

    fn write_u32(&mut self, i: u32) {
        self.write_u64(u64::from(i));
    }

    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    fn write_usize(&mut self, i: usize) {
        self.write_u64(i as u64);
    }
}

/// A hash map with the fixed hasher.
pub type FixedMap<K, V> = HashMap<K, V, BuildHasherDefault<FixedHasher>>;

/// A new empty map with the fixed hasher.
pub fn fixed_map<K, V>() -> FixedMap<K, V> {
    HashMap::with_hasher(BuildHasherDefault::default())
}

/// Fractional bits of [`log2_q16`].
pub const Q: u32 = 16;

/// `log2(x)` in fixed point with 16 fractional bits, for `x ≥ 1`; integers only.
///
/// The fraction is computed by repeated squaring: exact to the last bit except
/// for the truncation of each squaring (error below 2⁻¹⁵).
///
/// ```
/// use monade_core::mix::log2_q16;
/// assert_eq!(log2_q16(1), 0);
/// assert_eq!(log2_q16(8), 3 << 16);
/// assert_eq!(log2_q16(3) >> 12, 25); // log2 3 = 1.58496…, × 16 = 25.36
/// ```
pub fn log2_q16(x: u64) -> u64 {
    if x < SMALL as u64 {
        return LOG2_SMALL[x as usize] as u64;
    }
    log2_slow(x)
}

/// Arguments below this read [`log2_q16`] from a table (the binary events of the mixer
/// have a total of 4096; 0.9.8). The same values as the computation.
const SMALL: usize = 4097;

static LOG2_SMALL: [u32; SMALL] = {
    let mut t = [0u32; SMALL];
    let mut x = 0;
    while x < SMALL {
        t[x] = log2_slow(x as u64) as u32;
        x += 1;
    }
    t
};

const fn log2_slow(x: u64) -> u64 {
    if x <= 1 {
        return 0;
    }
    let n = 63 - x.leading_zeros() as u64;
    // Mantissa in Q32: m in [2^32, 2^33).
    let mut m: u128 = if n <= 32 {
        (x as u128) << (32 - n)
    } else {
        (x as u128) >> (n - 32)
    };
    let mut frac = 0u64;
    let mut i = 1;
    while i <= Q {
        m = (m * m) >> 32;
        if m >= (1u128 << 33) {
            m >>= 1;
            frac |= 1 << (Q - i);
        }
        i += 1;
    }
    (n << Q) | frac
}

/// The code length, in Q16 bits, of an event of probability `num / den`.
pub fn cost_q16(num: u64, den: u64) -> u64 {
    log2_q16(den).saturating_sub(log2_q16(num.max(1)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::hash::BuildHasher;

    #[test]
    fn log2_known_values() {
        assert_eq!(log2_q16(0), 0);
        assert_eq!(log2_q16(2), 1 << 16);
        assert_eq!(log2_q16(1 << 40), 40 << 16);
        // log2(10) = 3.321928… → 217706.6 in Q16.
        let l = log2_q16(10);
        assert!((217_705..=217_707).contains(&l), "{l}");
        // log2(1000003) = 19.93157… → 1306236 in Q16.
        let l = log2_q16(1_000_003);
        assert!((1_306_234..=1_306_238).contains(&l), "{l}");
        assert_eq!(cost_q16(1, 2), 1 << 16);
        assert_eq!(cost_q16(4, 4), 0);
    }

    #[test]
    fn the_table_equals_the_computation() {
        for x in 0..SMALL as u64 + 3 {
            assert_eq!(log2_q16(x), log2_slow(x), "{x}");
        }
    }

    #[test]
    fn monotonic() {
        let mut last = 0;
        for x in 1..5000u64 {
            let l = log2_q16(x);
            assert!(l >= last);
            last = l;
        }
    }

    #[test]
    fn hasher_is_fixed() {
        let h = |v: u64| BuildHasherDefault::<FixedHasher>::default().hash_one(v);
        assert_eq!(h(42), h(42));
        assert_ne!(h(42), h(43));
        assert_ne!(mix64(0), mix64(1));
    }
}
