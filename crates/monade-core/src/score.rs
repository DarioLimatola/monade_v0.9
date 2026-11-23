//! The score: the metadata byte of an atom, and the strength of every learned link.
//!
//! | Value | Meaning |
//! |---|---|
//! | 255 | reserved, unused (council 24: the foundations live in the specifications) |
//! | 2…254 | strength |
//! | 1 | the weakest live score |
//! | 0 | deleted: the void |
//!
//! The byte format is unchanged since 0.8.0: 255 keeps its value and is never set by learning
//! nor deleted by sleep, so a mind of any version reads the same. Learning raises a score one
//! step at a time and never reaches 255; a link at 254 that is rewarded first halves every
//! score of its record (in the table). Sleep (0.9.7) never lowers a score: when memory is
//! nearly full it deletes the weakest links, from the lowest score upward
//! ([`crate::table`]). Nothing revives a deleted structure.
//!
//! # Example
//!
//! ```
//! use monade_core::score::Score;
//! let mut s = Score::INITIAL;
//! s.reward();
//! assert_eq!(s.get(), Score::INITIAL.get() + 1);
//! s.penalize();
//! assert_eq!(s, Score::INITIAL);
//! ```

/// One score.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
pub struct Score(u8);

impl Score {
    /// Deleted: the void.
    pub const VOID: Score = Score(0);
    /// The weakest live score: the first deleted by a sleep under memory pressure.
    pub const DELETE: Score = Score(1);
    /// The score of a new link (the first link of a new context may start higher: information
    /// inheritance, 0.9.7).
    pub const INITIAL: Score = Score(2);
    /// The highest score learning can reach.
    pub const MAX_LEARNED: Score = Score(254);
    /// 255: reserved and unused (council 24). Once "foundational"; kept so that the byte format
    /// stays the same: learning never sets it and sleep never deletes it.
    pub const FOUNDATIONAL: Score = Score(255);

    /// A score from its byte.
    pub const fn new(b: u8) -> Score {
        Score(b)
    }

    /// The byte.
    pub const fn get(self) -> u8 {
        self.0
    }

    /// Exists (not deleted).
    pub const fn is_alive(self) -> bool {
        self.0 != 0
    }

    /// The reserved value 255 ([`Score::FOUNDATIONAL`]).
    pub const fn is_foundational(self) -> bool {
        self.0 == 255
    }

    /// One step up (a confirmed prediction, a co-activation), up to 254.
    pub fn reward(&mut self) {
        if (2..254).contains(&self.0) {
            self.0 += 1;
        }
    }

    /// One step down, down to 1. Not used by the mind of 0.9.7: a wrong first choice counts an
    /// error in its context (decision 2C), never −1 to a score.
    pub fn penalize(&mut self) {
        if (2..=254).contains(&self.0) {
            self.0 -= 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn edges() {
        let mut f = Score::FOUNDATIONAL;
        f.reward();
        f.penalize();
        assert_eq!(f, Score::FOUNDATIONAL);
        let mut top = Score::MAX_LEARNED;
        top.reward();
        assert_eq!(top, Score::MAX_LEARNED);
        let mut d = Score::DELETE;
        d.reward();
        assert_eq!(d, Score::DELETE, "the weakest score is not raised");
        d.penalize();
        assert_eq!(d, Score::DELETE);
        let mut v = Score::VOID;
        v.reward();
        v.penalize();
        assert_eq!(v, Score::VOID, "a deleted structure is not revived");
        let mut low = Score::INITIAL;
        low.penalize();
        assert_eq!(low, Score::DELETE);
    }

    proptest! {
        #[test]
        fn learning_never_reaches_255(b in 0u8..255, ops in proptest::collection::vec(0u8..2, 0..600)) {
            let mut s = Score::new(b);
            for op in ops {
                match op {
                    0 => s.reward(),
                    _ => s.penalize(),
                }
                prop_assert!(s.get() < 255);
            }
        }
    }
}
