//! The scars: what was explored and deleted, remembered in a Bloom filter.
//!
//! A deleted structure returns to zero, so zero alone cannot say "never explored"
//! from "explored and found useless". The scars keep that difference at a cost of a
//! few bits per structure. Two generations: a scar fades after two sleeps.
//!
//! A scar delays, it does not forbid (0.9.7): the table lets a scarred link come back at its
//! second sighting, as the doorkeeper does for a new context ([`crate::table`]). Measured
//! with the table under pressure, a scar that forbade until it faded cost bits.
//!
//! A Bloom filter never forgets a scar it holds (no false negatives); it may rarely
//! report a scar for a structure never deleted (a false positive).
//!
//! # Example
//!
//! ```
//! use monade_core::scars::Scars;
//! let mut s = Scars::new(1 << 16);
//! s.mark(42);
//! assert!(s.has(42));
//! s.sleep();
//! s.sleep();
//! assert!(!s.has(42));
//! ```

use crate::mix::mix64;

/// Hashes per key.
const K: u64 = 4;

/// Two generations of a Bloom filter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Scars {
    current: Vec<u64>,
    previous: Vec<u64>,
    marked: u64,
}

impl Scars {
    /// A filter of `bits` bits per generation (rounded up to a multiple of 64, at least 64).
    pub fn new(bits: usize) -> Scars {
        let words = bits.div_ceil(64).max(1);
        Scars {
            current: vec![0; words],
            previous: vec![0; words],
            marked: 0,
        }
    }

    fn positions(&self, key: u64) -> impl Iterator<Item = (usize, u64)> + '_ {
        let n = (self.current.len() * 64) as u64;
        let h1 = mix64(key);
        let h2 = mix64(h1) | 1;
        (0..K).map(move |i| {
            let p = h1.wrapping_add(i.wrapping_mul(h2)) % n;
            ((p / 64) as usize, 1u64 << (p % 64))
        })
    }

    /// Marks a deleted structure.
    pub fn mark(&mut self, key: u64) {
        let pos: Vec<(usize, u64)> = self.positions(key).collect();
        for (w, bit) in pos {
            self.current[w] |= bit;
        }
        self.marked += 1;
    }

    /// Whether a structure carries a scar (rarely a false positive).
    pub fn has(&self, key: u64) -> bool {
        let in_gen = |g: &Vec<u64>| self.positions(key).all(|(w, bit)| g[w] & bit != 0);
        in_gen(&self.current) || in_gen(&self.previous)
    }

    /// Sleep: the oldest generation fades.
    pub fn sleep(&mut self) {
        self.previous = std::mem::replace(&mut self.current, vec![0; self.previous.len()]);
    }

    /// Scars marked since creation.
    pub fn marked(&self) -> u64 {
        self.marked
    }

    /// The two generations as words, for saving (current first).
    pub fn words(&self) -> (&[u64], &[u64], u64) {
        (&self.current, &self.previous, self.marked)
    }

    /// Restores a filter from its saved words.
    pub fn from_words(current: Vec<u64>, previous: Vec<u64>, marked: u64) -> Option<Scars> {
        (current.len() == previous.len() && !current.is_empty()).then_some(Scars {
            current,
            previous,
            marked,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_false_negatives_few_false_positives() {
        let mut s = Scars::new(1 << 16);
        for k in 0..2000u64 {
            s.mark(k);
        }
        assert!((0..2000u64).all(|k| s.has(k)));
        let fp = (10_000..20_000u64).filter(|&k| s.has(k)).count();
        // 2000 keys in 65536 bits with 4 hashes: about 0.1% false positives.
        assert!(fp < 100, "{fp}");
        assert_eq!(s.marked(), 2000);
    }

    #[test]
    fn fades_after_two_sleeps() {
        let mut s = Scars::new(256);
        s.mark(7);
        s.sleep();
        assert!(s.has(7));
        s.sleep();
        assert!(!s.has(7));
        let (c, p, m) = s.words();
        assert_eq!(
            Scars::from_words(c.to_vec(), p.to_vec(), m),
            Some(s.clone())
        );
    }
}
