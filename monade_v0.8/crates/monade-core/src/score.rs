//! The score: the metadata byte of an atom, and the strength of every learned link.
//!
//! | Value | Meaning |
//! |---|---|
//! | 255 | foundational: set only by the author, never changes |
//! | 2…254 | strength |
//! | 1 | to be deleted (at the next sleep) |
//! | 0 | deleted: the void |
//!
//! Learning changes the score by one step at a time; it never reaches 255 and never
//! revives a deleted structure.
//!
//! # Example
//!
//! ```
//! use monade_core::score::Score;
//! let mut s = Score::INITIAL;
//! s.reward();
//! assert_eq!(s.get(), Score::INITIAL.get() + 1);
//! s.decay();
//! assert_eq!(s, Score::INITIAL);
//! ```

/// One score.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
pub struct Score(u8);

impl Score {
    /// Deleted: the void.
    pub const VOID: Score = Score(0);
    /// To be deleted at the next sleep.
    pub const DELETE: Score = Score(1);
    /// The score of a newly created structure (Proposed; pre-registered).
    pub const INITIAL: Score = Score(2);
    /// The highest score learning can reach.
    pub const MAX_LEARNED: Score = Score(254);
    /// Foundational: set only by the author.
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

    /// Foundational.
    pub const fn is_foundational(self) -> bool {
        self.0 == 255
    }

    /// One step up (a confirmed prediction, a co-activation), up to 254.
    pub fn reward(&mut self) {
        if (2..254).contains(&self.0) {
            self.0 += 1;
        }
    }

    /// One step down (a wrong prediction), down to 1 (to be deleted).
    pub fn penalize(&mut self) {
        if (2..=254).contains(&self.0) {
            self.0 -= 1;
        }
    }

    /// Sleep: one step down; 1 becomes 0 (deleted). 255 and 0 never change.
    /// Returns `true` if the structure has just been deleted.
    pub fn decay(&mut self) -> bool {
        match self.0 {
            0 | 255 => false,
            1 => {
                self.0 = 0;
                true
            }
            _ => {
                self.0 -= 1;
                false
            }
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
        assert!(!f.decay());
        assert_eq!(f, Score::FOUNDATIONAL);
        let mut top = Score::MAX_LEARNED;
        top.reward();
        assert_eq!(top, Score::MAX_LEARNED);
        let mut d = Score::DELETE;
        d.reward();
        assert_eq!(d, Score::DELETE, "a structure to delete is not revived");
        assert!(d.decay());
        assert_eq!(d, Score::VOID);
        let mut v = Score::VOID;
        v.reward();
        assert!(!v.decay());
        assert_eq!(v, Score::VOID);
        let mut low = Score::INITIAL;
        low.penalize();
        assert_eq!(low, Score::DELETE);
    }

    proptest! {
        #[test]
        fn learning_never_reaches_foundational(b in 0u8..255, ops in proptest::collection::vec(0u8..3, 0..600)) {
            let mut s = Score::new(b);
            for op in ops {
                match op {
                    0 => s.reward(),
                    1 => s.penalize(),
                    _ => { s.decay(); }
                }
                prop_assert!(s.get() < 255);
            }
        }
    }
}
