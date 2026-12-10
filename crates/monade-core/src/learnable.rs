//! One cycle for every structure that learns (A1, 2026-12-09): propose → evaluate on the
//! second half → accept, as an MDL choice. The same rule on every plane (grammar, recursion):
//! the programs of Logos ([`crate::logos::search`]), the concepts of the words (the exchange,
//! [`crate::concepts::Exchange`]).
//!
//! A structure gives its candidates in a fixed order ([`Learnable::propose`]), the length of
//! each in bits ([`Learnable::cost_bits`]) and the bits each saves at every position of its
//! data, prequentially, over the code it has now ([`Learnable::gains`]). [`learn`] then:
//!
//! - scores every candidate on the first half: its gains there minus its length;
//! - keeps the best [`SHORTLIST`] and confirms them on the second half: a candidate is
//!   accepted if its gain there, minus its length, minus `log2 K` (`K` the candidates tried:
//!   the price of choosing among many), stays above 0 at the lower 95 % bound over blocks of
//!   [`BLOCK`] positions;
//! - gives the accepted, best first, to [`Learnable::apply`].
//!
//! Integers only; candidates scored in parallel in fixed chunks, so the result does not
//! depend on the threads.
//!
//! # Example
//!
//! ```
//! use monade_core::learnable::{learn, Learnable, BLOCK};
//! // Two candidates: one saves 1 bit at every position, one nothing.
//! struct Two(Vec<u8>);
//! impl Learnable for Two {
//!     type Candidate = u8;
//!     fn propose(&self) -> Vec<u8> {
//!         vec![0, 1]
//!     }
//!     fn cost_bits(&self, _: &u8) -> u64 {
//!         8
//!     }
//!     fn gains(&self, c: &u8) -> Vec<i64> {
//!         vec![i64::from(*c) << 16; 64 * BLOCK]
//!     }
//!     fn apply(&mut self, accepted: Vec<(u8, i64)>) {
//!         self.0 = accepted.into_iter().map(|a| a.0).collect();
//!     }
//! }
//! let mut t = Two(Vec::new());
//! assert_eq!(learn(&mut t), 2);
//! assert_eq!(t.0, vec![1]);
//! ```

/// Candidates kept after the first half, confirmed on the second.
pub const SHORTLIST: usize = 16;
/// Positions of a block of the confidence bound (neighbouring positions are correlated).
pub const BLOCK: usize = 256;

/// A structure that learns by the cycle of [`learn`].
pub trait Learnable: Sync {
    /// A candidate change of the structure.
    type Candidate: Send + Sync;
    /// The candidates, in a fixed order (their number is the `K` of the price `log2 K`).
    fn propose(&self) -> Vec<Self::Candidate>;
    /// The length of a candidate in bits (its cost, MDL).
    fn cost_bits(&self, c: &Self::Candidate) -> u64;
    /// The bits (Q16) the candidate saves at every position of the data, over the code the
    /// structure has now, prequentially (counts updated only after each position).
    fn gains(&self, c: &Self::Candidate) -> Vec<i64>;
    /// Takes the candidates accepted with their gains on the second half (Q16), best first.
    fn apply(&mut self, accepted: Vec<(Self::Candidate, i64)>);
}

/// The integer square root.
fn isqrt(x: u64) -> u64 {
    if x < 2 {
        return x;
    }
    let mut r = (x as u128).isqrt() as u64;
    while r * r > x {
        r -= 1;
    }
    r
}

/// The cycle: propose, score on the first half, confirm on the second, apply. Returns the
/// candidates tried (`K`).
pub fn learn<L: Learnable>(l: &mut L) -> usize {
    let all = l.propose();
    let tried = all.len();
    if tried == 0 {
        l.apply(Vec::new());
        return 0;
    }
    let me: &L = l;
    let score = |c: &L::Candidate| {
        let gains = me.gains(c);
        let half = gains.len() / 2;
        let cost = (me.cost_bits(c) << 16) as i64;
        (gains[..half].iter().sum::<i64>() - cost, gains)
    };
    let chunk = all.len().div_ceil(8).max(1);
    let parts: Vec<Vec<(i64, Vec<i64>)>> = std::thread::scope(|sc| {
        let handles: Vec<_> = all
            .chunks(chunk)
            .map(|c| sc.spawn(move || c.iter().map(score).collect::<Vec<_>>()))
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().unwrap_or_default())
            .collect()
    });
    let mut scored: Vec<(i64, usize, L::Candidate, Vec<i64>)> = parts
        .into_iter()
        .flatten()
        .zip(all)
        .enumerate()
        .map(|(ci, ((a, gains), c))| (a, ci, c, gains))
        .collect();
    scored.sort_by_key(|s| (core::cmp::Reverse(s.0), s.1));
    scored.truncate(SHORTLIST);
    let price = crate::mix::log2_q16(tried as u64) as i64;
    let mut confirmed: Vec<(i64, usize, L::Candidate)> = Vec::new();
    for (_, ci, c, gains) in scored {
        let b = &gains[gains.len() / 2..];
        let blocks: Vec<i64> = b.chunks_exact(BLOCK).map(|c| c.iter().sum()).collect();
        if blocks.is_empty() {
            continue;
        }
        let k = blocks.len() as i64;
        let sum: i64 = blocks.iter().sum();
        let mean = sum / k;
        let var = blocks
            .iter()
            .map(|&x| ((x - mean) as i128).pow(2))
            .sum::<i128>()
            / (k - 1).max(1) as i128;
        // 1.645 · sd · sqrt(k), in integers.
        let bound = 1645
            * isqrt((var.min(i128::from(u64::MAX)) as u64).saturating_mul(k as u64)) as i64
            / 1000;
        let gain = sum - ((me.cost_bits(&c) << 16) as i64) - price;
        if gain - bound > 0 {
            confirmed.push((gain, ci, c));
        }
    }
    confirmed.sort_by_key(|c| (core::cmp::Reverse(c.0), c.1));
    l.apply(confirmed.into_iter().map(|(g, _, c)| (c, g)).collect());
    tried
}
