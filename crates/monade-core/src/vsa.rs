//! Vectors of groups (vector symbolic architecture, Kanerva): up to 8 blocks of 512 bits joined
//! into one block of the same size, the parts still readable from it.
//!
//! The same rule at every level (structure v8, rule 2: always 1 : 8): 8 word signatures make
//! a group, 8 groups a sentence, 8 sentences a paragraph, and so on; beyond 8 parts a level
//! holds references (handles), not more parts, because a majority of more than 8 loses its
//! parts in the noise.
//!
//! - **Bind** a part to its place: XOR with the fixed **role** of the place
//!   ([`Roles::new`]: 8 blocks of the generated space, names `vsa.role.0` … `vsa.role.7`).
//!   XOR is its own inverse and keeps Hamming distances exactly.
//! - **Bundle** the bound parts: the bitwise [`majority`]. With an even number of parts one
//!   more fixed block (name `vsa.tie`) breaks the ties, so a bundle of 8 is a majority of 9:
//!   no bit is set by the tie rule alone, and a bundle of bundles stays balanced.
//! - **Read** part `k`: XOR with role `k` gives a block near the part (for random blocks, about
//!   186 of 512 bits differ against 256 for any other block); the nearest known block by Hamming
//!   is the part ([`crate::signature::nearest`]).
//!
//! Integers only; the same parts give the same block on every machine. The engine of
//! prediction does not use these vectors yet (test C of the neural plan).
//!
//! # Example
//!
//! ```
//! use monade_core::space::Space;
//! use monade_core::vsa::Roles;
//! use monade_core::signature::index;
//! let s = Space::genesis();
//! let roles = Roles::new(&s);
//! let words = ["il", "gatto", "dorme", "sul", "divano", "di", "casa", "mia"];
//! let parts: Vec<_> = words.iter().map(|w| index(&s, w)).collect();
//! let v = roles.bundle(&parts).unwrap();
//! let ids: Vec<u32> = (0..parts.len() as u32).collect();
//! assert_eq!(roles.recover(&v, parts.len(), &parts, &ids), ids);
//! ```

use crate::signature::nearest;
use crate::size::Size;
use crate::space::Space;
use crate::word::{majority, Block, Word};
use core::fmt;

/// The most parts of one bundle (1 : 8).
pub const PARTS: usize = 8;

/// Errors of the bundles.
///
/// # Example
///
/// ```
/// use monade_core::space::Space;
/// use monade_core::vsa::{Roles, VsaError};
/// let r = Roles::new(&Space::genesis());
/// assert_eq!(r.bundle(&[]), Err(VsaError::Parts(0)));
/// ```
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum VsaError {
    /// A bundle holds 1 to 8 parts.
    Parts(usize),
}

impl fmt::Display for VsaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            VsaError::Parts(n) => write!(f, "a bundle holds 1 to {PARTS} parts, not {n}"),
        }
    }
}

impl std::error::Error for VsaError {}

/// The fixed blocks of the bundles: the role of each of the 8 places and the tie breaker.
///
/// # Example
///
/// ```
/// use monade_core::space::Space;
/// use monade_core::vsa::Roles;
/// let r = Roles::new(&Space::genesis());
/// let d = r.role(0).hamming(&r.role(1));
/// assert!(d > 190 && d < 322); // independent: about half the bits differ
/// ```
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Roles {
    roles: [Block; PARTS],
    tie: Block,
}

fn named(space: &Space, name: &str) -> Block {
    let v = space.named(name, Size::BLOCK);
    let mut b = Block::ZERO;
    for (o, w) in b.0.iter_mut().zip(v) {
        *o = w;
    }
    b
}

impl Roles {
    /// The roles and the tie breaker of a generated space.
    ///
    /// # Example
    ///
    /// ```
    /// use monade_core::space::Space;
    /// use monade_core::vsa::Roles;
    /// assert_eq!(Roles::new(&Space::genesis()), Roles::new(&Space::genesis()));
    /// ```
    pub fn new(space: &Space) -> Roles {
        let mut roles = [Block::ZERO; PARTS];
        for (k, r) in roles.iter_mut().enumerate() {
            *r = named(space, &format!("vsa.role.{k}"));
        }
        Roles {
            roles,
            tie: named(space, "vsa.tie"),
        }
    }

    /// The role of place `k` (taken modulo 8).
    ///
    /// # Example
    ///
    /// ```
    /// use monade_core::space::Space;
    /// use monade_core::vsa::Roles;
    /// let r = Roles::new(&Space::genesis());
    /// assert_eq!(r.role(9), r.role(1));
    /// ```
    pub fn role(&self, k: usize) -> Block {
        self.roles[k % PARTS]
    }

    /// The tie breaker.
    ///
    /// # Example
    ///
    /// ```
    /// use monade_core::space::Space;
    /// use monade_core::vsa::Roles;
    /// assert!(Roles::new(&Space::genesis()).tie().popcount() > 0);
    /// ```
    pub fn tie(&self) -> Block {
        self.tie
    }

    /// Part `part` bound to place `k`: XOR with its role. Also unbinds (XOR is its own inverse).
    ///
    /// # Example
    ///
    /// ```
    /// use monade_core::space::Space;
    /// use monade_core::vsa::Roles;
    /// use monade_core::word::Block;
    /// let r = Roles::new(&Space::genesis());
    /// let b = r.bind(&Block::ZERO, 3);
    /// assert_eq!(r.bind(&b, 3), Block::ZERO);
    /// ```
    pub fn bind(&self, part: &Block, k: usize) -> Block {
        part.xor(&self.role(k))
    }

    /// The bundle of 1 to 8 parts, part `k` at place `k`: the majority of the bound parts,
    /// with the tie breaker when their number is even.
    ///
    /// # Example
    ///
    /// ```
    /// use monade_core::space::Space;
    /// use monade_core::vsa::Roles;
    /// use monade_core::word::Block;
    /// let r = Roles::new(&Space::genesis());
    /// // One part: the part bound to place 0.
    /// assert_eq!(r.bundle(&[Block::ZERO]).unwrap(), r.role(0));
    /// ```
    pub fn bundle(&self, parts: &[Block]) -> Result<Block, VsaError> {
        let n = parts.len();
        if n == 0 || n > PARTS {
            return Err(VsaError::Parts(n));
        }
        let mut bound: Vec<Block> = parts
            .iter()
            .enumerate()
            .map(|(k, p)| self.bind(p, k))
            .collect();
        if n.is_multiple_of(2) {
            bound.push(self.tie);
        }
        let inputs: Vec<&[Word]> = bound.iter().map(|b| &b.0[..]).collect();
        let mut out = Block::ZERO;
        majority(&inputs, &mut out.0).map_err(|_| VsaError::Parts(n))?;
        Ok(out)
    }

    /// The `n` parts read back from a bundle: for each place, the nearest of `candidates`
    /// (ids into `known`) by Hamming distance after unbinding; ties go to the lowest id.
    ///
    /// # Example
    ///
    /// ```
    /// use monade_core::space::Space;
    /// use monade_core::vsa::Roles;
    /// use monade_core::signature::index;
    /// let s = Space::genesis();
    /// let r = Roles::new(&s);
    /// let known: Vec<_> = ["a", "b", "c"].iter().map(|w| index(&s, w)).collect();
    /// let v = r.bundle(&[known[2], known[0]]).unwrap();
    /// assert_eq!(r.recover(&v, 2, &known, &[0, 1, 2]), vec![2, 0]);
    /// ```
    pub fn recover(
        &self,
        bundle: &Block,
        n: usize,
        known: &[Block],
        candidates: &[u32],
    ) -> Vec<u32> {
        (0..n.min(PARTS))
            .filter_map(|k| {
                let q = self.bind(bundle, k);
                nearest(known, &q, candidates, 1, None)
                    .first()
                    .map(|(c, _)| *c)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mix::mix64;
    use crate::oracle;
    use proptest::prelude::*;

    fn random(seed: u64) -> Block {
        let mut b = Block::ZERO;
        for (j, w) in b.0.iter_mut().enumerate() {
            *w = Word::new(mix64(seed.wrapping_mul(8).wrapping_add(j as u64)));
        }
        b
    }

    fn block(words: [u64; 8]) -> Block {
        Block(words.map(Word::new))
    }

    proptest! {
        #[test]
        fn bundle_equals_oracle(
            parts in proptest::collection::vec(proptest::array::uniform8(any::<u64>()), 1..=8)
        ) {
            let r = Roles::new(&Space::genesis());
            let parts: Vec<Block> = parts.into_iter().map(block).collect();
            let roles: Vec<Block> = (0..PARTS).map(|k| r.role(k)).collect();
            prop_assert_eq!(
                r.bundle(&parts).unwrap(),
                oracle::bundle(&parts, &roles, &r.tie())
            );
        }

        #[test]
        fn bind_is_its_own_inverse(p in proptest::array::uniform8(any::<u64>()), k in 0usize..8) {
            let r = Roles::new(&Space::genesis());
            let p = block(p);
            prop_assert_eq!(r.bind(&r.bind(&p, k), k), p);
        }
    }

    #[test]
    fn sizes_out_of_range_are_refused() {
        let r = Roles::new(&Space::genesis());
        assert_eq!(r.bundle(&[]), Err(VsaError::Parts(0)));
        assert_eq!(r.bundle(&[Block::ZERO; 9]), Err(VsaError::Parts(9)));
    }

    /// Expected value, computed before the run (binomial): a bound part agrees with a bundle
    /// of 8 (majority of 9) on a bit with probability 1/2 + C(8,4)/2^9 = 0.637, so its
    /// distance is about 186 ± 11 bits, any other block 256 ± 11; among 512 random blocks
    /// every part of 64 bundles must come back (the nearest wrong block is ~4 sigma away; the
    /// simulation of the plan gave 99.4 % per part against 4,096 blocks).
    #[test]
    fn eight_random_parts_come_back() {
        let r = Roles::new(&Space::genesis());
        let known: Vec<Block> = (0..512).map(random).collect();
        let ids: Vec<u32> = (0..512).collect();
        let (mut right, mut total) = (0u32, 0u32);
        for g in 0..64u64 {
            let pick: Vec<u32> = (0..8).map(|k| (mix64(g * 8 + k) % 512) as u32).collect();
            let parts: Vec<Block> = pick.iter().map(|&i| known[i as usize]).collect();
            let v = r.bundle(&parts).unwrap();
            let back = r.recover(&v, 8, &known, &ids);
            right += back.iter().zip(&pick).filter(|(a, b)| a == b).count() as u32;
            total += 8;
        }
        assert!(right * 100 >= total * 99, "{right} of {total}");
    }

    /// The control that must fail: the same parts at other places do not come back.
    #[test]
    fn parts_read_at_the_wrong_place_do_not_come_back() {
        let r = Roles::new(&Space::genesis());
        let known: Vec<Block> = (0..512).map(random).collect();
        let ids: Vec<u32> = (0..512).collect();
        let parts: Vec<Block> = (0..8).map(|i| known[i]).collect();
        let v = r.bundle(&parts).unwrap();
        let wrong = r.recover(&r.bind(&r.bind(&v, 0), 1), 8, &known, &ids);
        let hits = wrong
            .iter()
            .enumerate()
            .filter(|(k, &c)| c as usize == *k)
            .count();
        assert!(hits <= 1, "{wrong:?}");
    }

    #[test]
    fn a_bundle_of_bundles_keeps_its_groups() {
        let r = Roles::new(&Space::genesis());
        let known: Vec<Block> = (0..64).map(|i| random(1000 + i)).collect();
        let groups: Vec<Block> = known.chunks(8).map(|c| r.bundle(c).unwrap()).collect();
        let sentence = r.bundle(&groups).unwrap();
        let ids: Vec<u32> = (0..8).collect();
        assert_eq!(r.recover(&sentence, 8, &groups, &ids), ids);
    }
}
